"""Fixed-rate pulse estimation and synthesizable SystemVerilog export."""

from dataclasses import dataclass
from hashlib import sha256
from io import BytesIO
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.ndimage import gaussian_filter1d
from scipy.special import expit
from TypedUnit import ureg
from ..core.acquisition import magnitude


V3_HEADS = ("waveform", "high_resolution", "high_fidelity", "amplitude", "uncertainty")
V4_HEADS = (*V3_HEADS, "width_ratio")
_CHANNELS = {"tiny": 5, "standard": 10, "xl": 16, "v2": 10, "v3-nano": 3, "v3-standard": 5, "v3-precision": 10, "v4-nano": 3, "v4-standard": 5, "v4-precision": 10}
V2_RATIO = 0.26
_MODELS = {"unrolled": "stream.npz", "waveform": "waveform.npz", **{name: f"{name}.npz" for name in _CHANNELS}}


def deconvolve_waveform(*, trace, amplitude, sigma=5):
    """Sharpen a voltage trace using a pretrained fixed-point CNN.

    Parameters
    ----------
    trace : DeepPeak.Trace
        Baseline-corrected positive Gaussian pulses with a common width.
    amplitude : scalar or quantity
        Positive reference pulse height in trace storage units or a compatible
        quantity. One reference height maps to 4096 signed ADC counts.

    sigma : float or quantity, optional
        Measured input standard deviation in samples or time. Defaults to
        five samples, the native FPGA scale. Other widths (3 to 40 samples)
        use offline interpolation to and from the native grid.

    Returns
    -------
    ndarray or quantity
        One nonnegative amplitude per sample in the input storage unit, with
        core delay removed. The target sigma is
        0.3 times the input sigma. Training targets preserve isolated peak
        height. Integrated area changes. Edge estimates within roughly five
        input sigmas can be biased.
    """

    unit = trace.metadata.get("signal_unit")
    scale = magnitude(amplitude, unit=unit)
    if scale <= 0:
        raise ValueError("Reference amplitude must be positive.")
    width = trace.samples(sigma)
    if not 3 <= width <= 40:
        raise ValueError("Expected Gaussian sigma from 3 to 40 samples.")
    step = width / 5
    values = trace.signal
    if step != 1 and len(values) > 1:
        samples = np.arange(len(values))
        grid = np.arange(int(np.ceil((len(values) - 1) / step)) + 1) * step
        if step > 1:
            values = gaussian_filter1d(values, 0.45 * np.sqrt(step**2 - 1), mode="constant")
        values = CubicSpline(samples, values)(np.minimum(grid, samples[-1]))
    adc = np.floor(values / scale * 4096 + 0.5)
    if not np.all(np.isfinite(adc)) or np.any((adc < -32768) | (adc > 32767)):
        raise ValueError("Signal exceeds the signed ADC range at this reference amplitude.")
    core = Pipeline(model="waveform")
    result = core.run(adc=adc.astype(np.int16))["waveform"][core.latency :] * (scale / 4096)
    if step != 1 and len(values) > 1:
        result = np.maximum(0, CubicSpline(grid, result)(samples))
    return result * ureg.Unit(unit) if unit else result


def interpolate(*, waveform, valid=None, min_height=819):
    """Simulate the optional 14-clock parabolic readout after a waveform core.

    Parameters
    ----------
    waveform : array_like
        One nonnegative integer ADC code per clock (0 to 32767).
    valid : array_like of bool, optional
        All three samples must be valid to produce a strict local maximum.
    min_height : int
        Minimum center code before interpolation. No prominence test.

    Returns
    -------
    dict
        Arrays of length n + 14. Read index, signed Q12 sample offset
        and rounded unsigned height only at ticks marked valid.
    """
    codes = np.asarray(waveform)
    if codes.ndim != 1 or not codes.size or codes.dtype.kind not in "ui" or codes.max() > 32767 or codes.min() < 0:
        raise ValueError("Supply nonnegative 15-bit waveform codes.")
    if not isinstance(min_height, (int, np.integer)) or not 0 <= min_height <= 32767:
        raise ValueError("Expected a nonnegative 15-bit threshold.")
    mask = np.ones(codes.size, bool) if valid is None else np.asarray(valid)
    if mask.shape != codes.shape or mask.dtype != bool:
        raise ValueError("Expected aligned boolean validity.")
    codes = codes.astype(np.int64)
    left, center, right = codes[:-2], codes[1:-1], codes[2:]
    keep = mask[:-2] & mask[1:-1] & mask[2:] & (center >= min_height) & (center > left) & (center > right)
    indices = np.flatnonzero(keep) + 1
    delta = (right - left)[keep]
    quotient = (np.abs(delta) << 12) // (2 * center - left - right)[keep]
    ticks = indices + 14
    words = {key: np.zeros(len(codes) + 14, dtype=dtype) for key, dtype in (("valid", bool), ("index", np.uint32), ("offset_q12", np.int16), ("height", np.uint16))}
    words["valid"][ticks] = True
    words["index"][ticks] = indices
    words["offset_q12"][ticks] = np.sign(delta) * ((quotient + 1) // 2)
    words["height"][ticks] = center[keep] + ((np.abs(delta) * quotient + 16384) >> 15)
    return words


def available_models() -> tuple[str, ...]:
    """Return names of bundled FPGA models accepted by Pipeline."""
    return tuple(_MODELS)


@dataclass(frozen=True)
class Layer:
    """Static tapped filter bank with Q6 coefficients and Q18 biases."""

    weights: np.ndarray
    bias: np.ndarray
    spacing: int
    rectified: tuple

    @property
    def fan_in(self):
        """Largest number of nonzero products feeding one channel."""
        return int(np.count_nonzero(self.weights, axis=(0, 1)).max())

    @property
    def cycles(self):
        """Lookahead plus product, balanced reduction and activation registers."""
        return self.spacing * (len(self.weights) // 2) + 2 + self.fan_in.bit_length()


class DisconnectedLayer(ValueError):
    """Pruning removed all input weights from a convolution."""


class Pipeline:
    """Continuous signed 16-bit ADC stream with one result per input clock.

    Parameters
    ----------
    model : str
        Use "unrolled" for events or "waveform", "tiny", "standard", "xl", "v2" or a V3 or V4 profile for a sharpened
        sample stream. Only the event model accepts spacing and threshold.
    baseline : int
        Frozen ADC pedestal in counts. A unit pulse is 4096 counts.
    sigma : float, optional
        Width in samples, quantized to 1/256. V3 and V4 accept 3–12 and other conditioned networks accept 4–6.
    arithmetic : str
        V3 and V4 support uniform, mixed (8-bit outer layers), or shift-only taps.
    weight_bits : int
        Effective signed precision in the Q6 datapath, 4 to 8.
    noise_ratio : float, optional
        White RMS divided by reference height (0.002 to 0.07, or 0 to 0.07 for V3 and V4).
        Fold bias corrections into the exported network for bundled weights.
    drop_channels : int
        Remove low-norm hidden channels per layer. Requires revalidation.
    prune : int
        Suppress coefficients with absolute Q6 code at or below this cutoff.
    clock_frequency : float or quantity
        Requested clock frequency in Hz, subject to static timing analysis.
    spacing : int
        Dilation in ADC ticks, from one to eight. Trained sigma is roughly
        3.5 to 5.7 times this interval. Export a separate core per setting.
    threshold : int
        Minimum signed Q12 event logit. Scores are uncalibrated.
    weights : path-like, optional
        Numeric archive from the quantization-aware training script.
    """

    def __init__(self, *, model="unrolled", baseline=0, spacing=None, threshold=None, weights=None, sigma=None, clock_frequency=125e6, weight_bits=8, prune=0, drop_channels=0, noise_ratio=None, arithmetic="uniform"):
        if not isinstance(model, str) or model not in _MODELS:
            raise ValueError(f"Unknown FPGA model {model!r}. Available models: {', '.join(available_models())}")
        self.clock_frequency = magnitude(clock_frequency, unit="Hz")
        if self.clock_frequency <= 0:
            raise ValueError("Clock frequency must be positive.")
        if model not in _CHANNELS and (sigma is not None or weight_bits != 8 or prune or drop_channels):
            raise ValueError("Width and precision options require tiny, standard, xl or v2.")
        multi = model.startswith(("v3-", "v4-"))
        custom = model.startswith("v4-") and isinstance(weights, bytes)
        self.heads = V4_HEADS if model.startswith("v4-") else (V3_HEADS if multi else ("waveform",))
        if arithmetic != "uniform" and (not multi or arithmetic not in ("mixed", "shift")):
            raise ValueError("Mixed or shift arithmetic requires V3 or V4.")
        self.arithmetic = arithmetic
        self.noise_ratio = None
        self.noise_sha256 = None
        if noise_ratio is not None:
            self.noise_ratio = magnitude(noise_ratio, unit=None)
            if (weights is not None and not custom) or model not in _CHANNELS or not (0 if multi else 0.002) <= self.noise_ratio <= 0.07:
                raise ValueError("Noise ratio requires bundled conditioned weights and RMS/reference in [0.002, 0.07].")
        self.sigma = None
        if model in _CHANNELS:
            width = 5 if sigma is None else magnitude(sigma, unit=None)
            if multi and not 3 <= width <= 12:
                raise ValueError("V3 and V4 require sigma 3 to 12 samples.")
            if not multi and not 4 <= width <= 6:
                raise ValueError("Conditioned models support sigma 4 to 6 samples.")
            self.sigma = int(np.floor(width * 256 + 0.5)) / 256
        if not isinstance(weight_bits, int) or not 4 <= weight_bits <= 8 or not isinstance(prune, int) or not 0 <= prune < 128:
            raise ValueError("Choose 4–8 coefficient bits and a pruning cutoff in [0,127].")
        if not isinstance(drop_channels, int) or not 0 <= drop_channels < _CHANNELS.get(model, 1):
            raise ValueError("Keep at least one hidden channel per layer.")
        self.drop_channels = drop_channels
        self.weight_bits = weight_bits
        self.prune = prune
        self.model = model
        self.target_ratio = V2_RATIO if multi or model == "v2" else (None if model == "unrolled" else 0.3)
        waveform = model != "unrolled"
        if waveform and (spacing is not None or threshold is not None):
            raise ValueError("The waveform model has fixed taps and no event threshold.")
        spacing = 6 if spacing is None else spacing
        threshold = -4096 if threshold is None else threshold
        for value in (baseline, spacing, threshold):
            if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
                raise TypeError("Integer pedestal, spacing and threshold required.")
        if not -32768 <= baseline <= 32767 or not -32768 <= threshold <= 32767 or not 1 <= spacing <= 8:
            raise ValueError("Expected signed 16-bit codes and spacing from one to eight.")
        self.baseline = int(baseline)
        self.spacing = None if waveform else int(spacing)
        self._radius = 0 if waveform else int(spacing)
        self.threshold = None if waveform else int(threshold)
        path = Path("trained.npz") if custom else Path(weights) if weights is not None else Path(__file__).parents[1] / "weights" / _MODELS[model]
        wide = multi and self.sigma > 6
        if multi and not custom and (wide or self.sigma < 4):
            path = path.with_name(path.stem + ("-wide.npz" if wide else "-narrow.npz"))
        self.weights_path = path
        contents = weights if custom else path.read_bytes()
        self.weights_sha256 = sha256(contents).hexdigest()
        if multi:
            if (weights is not None and not custom) or drop_channels:
                raise ValueError("Use a supported V3 or V4 profile without channel removal.")
            self.slopes = []
            self.layers = []
            self.parameter_count = 0
            offset = self.sigma / (2 if wide else 1) - 5
            noise = 0 if self.noise_ratio is None else self.noise_ratio / 0.035 - 1
            dilations = (1, 2, 4, 1) if model.endswith("-nano") else (1, 2, 4, 5, 2, 1)
            if wide:
                dilations = (1, 4, 8, 2) if model.endswith("-nano") else (1, 4, 8, 10, 4, 1)
            with np.load(BytesIO(contents), allow_pickle=False) as archive:
                for i, dilation in enumerate(dilations):
                    kernel, bias, slope, shift, width_gain, noise_gain = [archive[f"{key}{i}"] for key in "wbsngh"]
                    channels = _CHANNELS[model]
                    out = len(self.heads) if i == len(dilations) - 1 else channels
                    taps = ((7, 3, 3, 3) if model.endswith("-nano") else (13, 5, 3, 3, 3, 5))[i]
                    if kernel.shape != (taps, 1 if i == 0 else channels, out) or not np.isfinite(kernel).all() or any(v.shape != (out,) or not np.isfinite(v).all() for v in (bias, slope, shift, width_gain, noise_gain)):
                        raise ValueError("Invalid multi-output coefficient archive.")
                    # Fold channel modulation once, before allocating hardware.
                    gain = 1 + offset * width_gain + noise * noise_gain
                    bits = 8 if arithmetic == "mixed" and i in (0, len(dilations) - 1) else weight_bits
                    step = 1 << (8 - bits)
                    codes = np.clip(np.floor(kernel * gain * 64 / step + 0.5) * step, -128, 128 - step)
                    if arithmetic == "shift":
                        codes = np.sign(codes) * np.minimum(64, 2 ** np.rint(np.log2(np.maximum(abs(codes), 1))))
                    taps = np.where(abs(codes) <= prune, 0, codes).astype(np.int8)
                    if not taps.any(axis=(0, 1)).all():
                        raise DisconnectedLayer("Coefficient pruning disconnected an output channel.")
                    biases = np.clip(np.floor((bias + offset * slope + noise * shift) * 262144 + 0.5), -2097152, 2097151).astype(np.int64)
                    if i == 0:
                        biases -= self.baseline * taps.sum(axis=(0, 1), dtype=np.int64)
                    self.parameter_count += taps.size + biases.size
                    self.layers.append(Layer(taps, biases, dilation, (True,) * len(bias)))
            return
        count = 6 if waveform else 5
        with np.load(BytesIO(contents), allow_pickle=False) as archive:
            weights = [archive[f"w{i}"] for i in range(count)]
            biases = [archive[f"b{i}"] for i in range(count)]
            self.slopes = [archive[f"s{i}"] for i in range(count)] if model in _CHANNELS else []
        self.parameter_count = sum(array.size for array in weights + biases + self.slopes)
        if waveform:
            channels = _CHANNELS.get(model, 10)
            shapes = [(13, 1, channels), (5, channels, channels), *[(3, channels, channels)] * 3, (5, channels, 1)]
        else:
            channels = len(biases[2])
            if channels not in (6, 12):
                raise ValueError("Unsupported channel count.")
            shapes = [(7, 1, 1), (5, 1, 1), (3, 3, channels), (3, channels, channels), (1, channels, 5)]
        for weight, bias, shape in zip(weights, biases, shapes):
            if weight.dtype != np.int8 or weight.shape != shape or bias.dtype != np.int32 or bias.shape != (shape[-1],) or np.any(abs(bias.astype(np.int64)) > 2097152):
                raise ValueError("Invalid weight archive.")
        if waveform:
            for i, slope in enumerate(self.slopes):
                if slope.shape != biases[i].shape or slope.dtype != np.int32 or np.any(abs(slope.astype(np.int64)) > 2097152):
                    raise ValueError("Invalid width coefficients.")
                biases[i] = biases[i] + np.floor(slope * (self.sigma - 5) + 0.5).astype(np.int64)
                step = 1 << (8 - weight_bits)
                reduced = np.clip(np.floor(weights[i] / step + 0.5) * step, -128, 128 - step)
                weights[i] = np.where(abs(reduced) <= prune, 0, reduced).astype(np.int8)
            if self.noise_ratio is not None:
                correction = (path.parent / ("v2-noise.npz" if model == "v2" else "noise.npz")).read_bytes()
                self.noise_sha256 = sha256(correction).hexdigest()
                with np.load(BytesIO(correction), allow_pickle=False) as noise:
                    for i, bias in enumerate(biases):
                        bias += np.floor((self.noise_ratio / 0.035 - 1) * noise[f"{model}{i}"] + 0.5).astype(np.int64)
            if drop_channels:
                # Remove entire filter maps and their downstream tap columns.
                for i in range(len(weights) - 1):
                    norm = np.linalg.norm(weights[i].astype(float), axis=(0, 1))
                    outgoing = np.linalg.norm(weights[i + 1].astype(float), axis=(0, 2))
                    keep = np.sort(np.argsort(norm * outgoing)[drop_channels:])
                    weights[i] = weights[i][:, :, keep]
                    biases[i] = biases[i][keep]
                    self.slopes[i] = self.slopes[i][keep]
                    weights[i + 1] = weights[i + 1][:, keep, :]
                self.parameter_count = sum(array.size for array in weights + biases + self.slopes)
            if self.slopes and any(not weight.any() for weight in weights):
                raise DisconnectedLayer("Pruning disconnected a layer.")
            # Fold pedestal subtraction into each first-layer dot product.
            biases[0] = biases[0] - self.baseline * weights[0].sum(axis=(0, 1), dtype=np.int64)
            self.layers = [Layer(weight, bias, dilation, (True,) * len(bias)) for weight, bias, dilation in zip(weights, biases, (1, 2, 4, 5, 2, 1))]
            return
        # The nine-tap low-pass FIR preserves the full sample rate.
        smoothing = np.array([4, 8, 8, 8, 8, 8, 8, 8, 4] if spacing > 1 else [64], np.int8)
        first = np.zeros((7, 1, 2), np.int8)
        first[3, 0, 0] = 64
        first[:, :, 1] = weights[0][:, :, 0]
        residual = np.zeros((11, 2, 3), np.int8)
        residual[5, 0, 0] = residual[5, 1, 1] = residual[5, 0, 2] = 64
        residual[:, 1, 2] = -np.rint(64 * np.exp(-0.5 * (np.arange(-5, 6) / 4) ** 2)).astype(np.int8)
        second = np.zeros((5, 3, 3), np.int8)
        second[2, 0, 0] = second[2, 1, 1] = second[2, 1, 2] = 64
        second[:, 2, 2] = weights[1][:, 0, 0]
        self.layers = [
            Layer(smoothing[:, None, None], np.array([-64 * self.baseline]), 1, (False,)),
            Layer(first, np.r_[0, biases[0]], self.spacing, (False, True)),
            Layer(residual, np.zeros(3, int), self.spacing, (False, True, False)),
            Layer(second, np.r_[0, 0, biases[1]], self.spacing, (False, True, True)),
            *[Layer(weights[i], biases[i], self.spacing, (i < 4,) * weights[i].shape[-1]) for i in range(2, 5)],
        ]
        self.score_lut = np.rint(65535 * expit((np.arange(256) - 128) / 16)).astype(np.uint16)

    def __repr__(self):
        """Summarize the selected model, arithmetic and clock contract."""
        spacing = "" if self.spacing is None else f"spacing={self.spacing} samples, "
        return f"FPGA Pipeline(model={self.model!r}, weights={self.weights_path.name!r}, parameters={self.parameter_count}, weights_dtype=INT8, activations=INT16, {spacing}latency={self.latency} clocks, throughput=1 sample/clock)"

    @property
    def latency(self):
        """Rising edges from input capture to aligned output including peak lookahead."""
        return sum(layer.cycles for layer in self.layers) + self._radius

    @property
    def resources(self):
        """Return structural counts before FPGA mapping and constant folding."""
        return dict(
            latency=self.latency,
            lookahead=sum(layer.spacing * (len(layer.weights) // 2) for layer in self.layers) + self._radius,
            nonzero_products=int(sum(np.count_nonzero(layer.weights) for layer in self.layers)),
            delay_bits=16 * (sum(layer.spacing * (len(layer.weights) - 1) * layer.weights.shape[1] for layer in self.layers) + 6 * self._radius) + 2 * self._radius,
            accumulator_bound=max(int((np.abs(layer.weights.astype(np.int64)).sum(axis=(0, 1)) * 32768 + abs(layer.bias.astype(np.int64)) + 32).max()) for layer in self.layers),
        )

    def report(self):
        """Return structural counts and nominal timing before placement and routing."""
        return dict(
            model=self.model,
            sigma=self.sigma,
            parameters=self.parameter_count,
            weight_bits=self.weight_bits,
            arithmetic=self.arithmetic,
            prune=self.prune,
            drop_channels=self.drop_channels,
            noise_ratio=self.noise_ratio,
            noise_sha256=self.noise_sha256,
            target_ratio=self.target_ratio,
            peak_latency=self.latency + 15 if self.target_ratio else None,
            clock_hz=self.clock_frequency,
            latency_ns=self.latency * 1e9 / self.clock_frequency,
            samples_per_clock=1,
            **self.resources,
        )

    def compare_arithmetic(self, *, adc):
        """Compare integer rounding and saturation against floating activations.

        Parameters
        ----------
        adc : array_like
            Signed 16-bit samples with the configured pedestal.

        Returns
        -------
        dict
            Aligned floating and integer predictions plus RMS and maximum
            absolute discrepancy in counts. Both use the same stored weights.
        """
        if self.model == "unrolled":
            raise ValueError("Arithmetic comparison requires a waveform model.")
        reference = self.run(adc=adc)["waveform"][self.latency :]
        signal = np.asarray(adc, float)[:, None]
        for i, layer in enumerate(self.layers):
            radius = layer.spacing * (len(layer.weights) // 2)
            padded = np.pad(signal, ((radius, radius), (0, 0)), constant_values=self.baseline if i == 0 else 0)
            accum = np.broadcast_to(layer.bias, (len(signal), len(layer.bias))).astype(float)
            for tap, matrix in enumerate(layer.weights):
                start = tap * layer.spacing
                accum += padded[start : start + len(signal)] @ matrix
            signal = np.maximum(0, accum / 64)
        error = signal[:, 0] - reference
        return dict(floating=signal[:, 0], integer=reference, rmse=float(np.sqrt(np.mean(error**2))), max_error=float(abs(error).max()))

    def run(self, *, adc, valid=None):
        """Simulate a reset stream and return clock-aligned integer results.

        Parameters
        ----------
        adc : array_like
            One signed 16-bit code per tick. No clipping is performed on input.
        valid : array_like of bool, optional
            False ticks insert zeros at every aligned stage. Time never pauses.

        Returns
        -------
        dict
            Integer arrays of length len(adc) + latency including pipeline fill
            and drain. Read outputs only on valid ticks. The waveform model
            returns valid, index and waveform (counts above the pedestal).
            V3 and V4 add high_resolution, high_fidelity, amplitude and uncertainty
            in the same units on the same ticks. V4 also emits the local
            width ratio in Q12 relative to configured sigma.
            For the event model, offset is in spacing
            intervals, sigma in units of four intervals, height and error in
            units of 4096 counts. These four fields and logit use 12 fractional
            bits. Score is a sigmoid lookup scaled by 65535.
        """
        adc = np.asarray(adc)
        if adc.ndim != 1 or not adc.size or adc.dtype.kind not in "iu" or adc.min() < -32768 or adc.max() > 32767:
            raise ValueError("Supply nonempty signed 16-bit integer samples.")
        valid = np.ones(len(adc), bool) if valid is None else np.asarray(valid)
        if valid.shape != adc.shape or valid.dtype != bool:
            raise ValueError("One boolean validity flag per sample required.")
        signal = np.where(valid, adc.astype(np.int64), self.baseline)[:, None]
        for index, layer in enumerate(self.layers):
            radius = layer.spacing * (len(layer.weights) // 2)
            padded = np.pad(signal, ((radius, radius), (0, 0)), constant_values=self.baseline if index == 0 else 0)
            accum = np.zeros((len(adc), len(layer.bias)), dtype=np.int64)
            for tap, matrix in enumerate(layer.weights):
                start = tap * layer.spacing
                accum += padded[start : start + len(adc)] @ matrix.astype(np.int64)
            signal = np.clip((accum + layer.bias + 32) >> 6, np.where(layer.rectified, 0, -32768), 32767)
            signal[~valid] = 0
        if self.model != "unrolled":
            output = dict(valid=valid, index=np.arange(len(adc), dtype=np.uint32), **dict(zip(self.heads, signal.T)))
            return {key: np.pad(values, (self.latency, 0)) for key, values in output.items()}
        logit, height, offset, sigma, error = signal.T
        padded = np.pad(np.where(valid, logit, -32769), self.spacing, constant_values=-32769)
        window = np.lib.stride_tricks.sliding_window_view(padded, 2 * self.spacing + 1)
        event = valid & (logit >= self.threshold) & (logit > window[:, : self.spacing].max(axis=1)) & (logit >= window[:, self.spacing + 1 :].max(axis=1))
        output = dict(valid=valid, event=event, index=np.arange(len(adc), dtype=np.uint32), logit=logit, score=self.score_lut[(logit >> 8) + 128], height=height.clip(0), offset=offset.clip(-4096, 4096), width=sigma.clip(0), error=error.clip(0))
        return {key: np.pad(values, (self.latency, 0)) for key, values in output.items()}

    def run_peaks(self, *, adc, valid=None, min_height=819):
        """Simulate the complete registered ADC-to-peak path.

        Parameters
        ----------
        adc, valid : array_like
            ADC codes and optional validity flags as in ``run``.
        min_height : int
            Minimum waveform center code in counts above the pedestal.

        Returns
        -------
        dict
            Clock-aligned peak words as in ``interpolate``, with core delay
            and one connecting register cycle included.
        """
        if self.target_ratio is None:
            raise ValueError("The peak interpolator requires waveform output.")
        words = self.run(adc=adc, valid=valid)
        return self._peak_words(words=words, min_height=min_height)

    def _peak_words(self, *, words, min_height=819):
        """Align selected heights to the registered interpolator timing."""
        peaks = interpolate(waveform=words["waveform"][self.latency :], valid=words["valid"][self.latency :], min_height=min_height)
        if "amplitude" in words:
            selected = peaks["valid"]
            peaks["height"][selected] = words["amplitude"][self.latency :][peaks["index"][selected]]
        return {key: np.pad(values, (self.latency + 1, 0)) for key, values in peaks.items()}

    def verify(self, *, executable="verilator"):
        """Execute generated bit-exact tests for waveform and registered peak streams.

        Returns
        -------
        dict
            Simulator logs by top module. Requires Verilator and a C++20 compiler.
        """
        if self.target_ratio is None:
            raise ValueError("Select a waveform core.")
        with TemporaryDirectory() as directory:
            self.export(directory=directory)
            logs = {}
            for top, sources in (("tb", ["deeppeak.sv"]), ("tb_axis", ["deeppeak_axis.sv"]), ("tb_interpolator", ["-DCHAIN", "deeppeak.sv", "peak_interpolator.sv", "deeppeak_peaks.sv"])):
                subprocess.run([executable, "--binary", "--timing", "-CFLAGS", "-std=c++20", "--top-module", top, *sources, top + ".sv"], cwd=directory, check=True, stdout=subprocess.PIPE)
                logs[top] = subprocess.run([Path(directory) / "obj_dir" / ("V" + top)], cwd=directory, check=True, capture_output=True, text=True).stdout
            return logs

    def synthesize(self, *, executable=None):
        """Return the generic Yosys synthesis log for the waveform core before technology mapping."""
        if self.target_ratio is None:
            raise ValueError("Select a waveform core.")
        program = executable or shutil.which("yosys") or "yowasp-yosys"
        with TemporaryDirectory() as directory:
            self.export(directory=directory)
            return subprocess.run([program, "-p", "read_verilog -sv deeppeak.sv; hierarchy -top deeppeak; proc; opt; wreduce; opt; check -assert; stat"], cwd=directory, check=True, text=True, stdout=subprocess.PIPE).stdout

    def export(self, *, directory):
        """Write a synthesizable RTL core, constraints, test vectors and testbench."""
        from .rtl import export

        return export(pipeline=self, directory=directory)


@dataclass(frozen=True, kw_only=True)
class Constraints:
    """Pre-mapping limits in clocks and nonzero products for signed 16-bit streams."""

    clock_frequency: object = 125e6
    max_latency: int = 100
    max_multipliers: int = 500
    input_bits: int = 16

    def __post_init__(self):
        if self.input_bits != 16 or magnitude(self.clock_frequency, unit="Hz") <= 0 or any(type(value) is not int or value < 1 for value in (self.max_latency, self.max_multipliers)):
            raise ValueError("Use signed 16-bit ADC words and positive clock and resource limits.")

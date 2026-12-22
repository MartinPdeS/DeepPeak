"""Fixed-rate pulse estimation and synthesizable SystemVerilog export."""

from dataclasses import dataclass
from hashlib import sha256
from io import BytesIO
from pathlib import Path
import numpy as np
from scipy.special import expit


_MODELS = {"unrolled": "stream.npz"}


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


class Pipeline:
    """Continuous signed 16-bit ADC stream with one result per input clock.

    Parameters
    ----------
    model : str
        FPGA architecture from available_models(). Defaults to "unrolled".
    baseline : int
        Frozen ADC pedestal in counts. A unit pulse is 4096 counts.
    spacing : int
        Dilation in ADC ticks, from one to eight. Trained sigma is roughly
        3.5 to 5.7 times this interval. Export a separate core per setting.
    threshold : int
        Minimum signed Q12 event logit. Scores are uncalibrated.
    weights : path-like, optional
        Numeric archive from the quantization-aware training script.
    """

    def __init__(self, *, model="unrolled", baseline=0, spacing=6, threshold=-4096, weights=None):
        if not isinstance(model, str) or model not in _MODELS:
            raise ValueError(f"Unknown FPGA model {model!r}. Available models: {', '.join(available_models())}")
        self.model = model
        for value in (baseline, spacing, threshold):
            if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
                raise TypeError("Integer pedestal, spacing and threshold required.")
        if not -32768 <= baseline <= 32767 or not -32768 <= threshold <= 32767 or not 1 <= spacing <= 8:
            raise ValueError("Expected signed 16-bit codes and spacing from one to eight.")
        self.baseline = int(baseline)
        self.spacing = int(spacing)
        self.threshold = int(threshold)
        path = Path(weights) if weights is not None else Path(__file__).parents[1] / "weights" / _MODELS[model]
        self.weights_path = path
        contents = path.read_bytes()
        self.weights_sha256 = sha256(contents).hexdigest()
        with np.load(BytesIO(contents), allow_pickle=False) as archive:
            weights = [archive[f"w{i}"] for i in range(5)]
            biases = [archive[f"b{i}"] for i in range(5)]
        self.parameter_count = sum(array.size for array in weights + biases)
        channels = len(biases[2])
        if channels not in (6, 12):
            raise ValueError("Unsupported channel count.")
        for weight, bias, shape in zip(weights, biases, [(7, 1, 1), (5, 1, 1), (3, 3, channels), (3, channels, channels), (1, channels, 5)]):
            if weight.dtype != np.int8 or weight.shape != shape or bias.dtype != np.int32 or bias.shape != (shape[-1],) or np.any(abs(bias.astype(np.int64)) > 2097152):
                raise ValueError("Invalid weight archive.")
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
        return f"FPGA Pipeline(model={self.model!r}, weights={self.weights_path.name!r}, parameters={self.parameter_count}, weights_dtype=INT8, activations=INT16, spacing={self.spacing} samples, latency={self.latency} clocks, throughput=1 sample/clock)"

    @property
    def latency(self):
        """Rising edges from input capture to aligned output including peak lookahead."""
        return sum(layer.cycles for layer in self.layers) + self.spacing

    @property
    def resources(self):
        """Return structural counts before FPGA mapping and constant folding."""
        return dict(
            latency=self.latency,
            lookahead=sum(layer.spacing * (len(layer.weights) // 2) for layer in self.layers) + self.spacing,
            nonzero_products=int(sum(np.count_nonzero(layer.weights) for layer in self.layers)),
            delay_bits=16 * (sum(layer.spacing * (len(layer.weights) - 1) * layer.weights.shape[1] for layer in self.layers) + 6 * self.spacing) + 2 * self.spacing,
            accumulator_bound=max(int((np.abs(layer.weights.astype(np.int64)).sum(axis=(0, 1)) * 32768 + abs(layer.bias.astype(np.int64)) + 32).max()) for layer in self.layers),
        )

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
            and drain. Read outputs only on valid ticks. Offset is in spacing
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
        logit, height, offset, sigma, error = signal.T
        padded = np.pad(np.where(valid, logit, -32769), self.spacing, constant_values=-32769)
        window = np.lib.stride_tricks.sliding_window_view(padded, 2 * self.spacing + 1)
        event = valid & (logit >= self.threshold) & (logit > window[:, : self.spacing].max(axis=1)) & (logit >= window[:, self.spacing + 1 :].max(axis=1))
        output = dict(valid=valid, event=event, index=np.arange(len(adc), dtype=np.uint32), logit=logit, score=self.score_lut[(logit >> 8) + 128], height=height.clip(0), offset=offset.clip(-4096, 4096), width=sigma.clip(0), error=error.clip(0))
        return {key: np.pad(values, (self.latency, 0)) for key, values in output.items()}

    def export(self, *, directory):
        """Write a synthesizable RTL core, constraints, test vectors and testbench."""
        from .rtl import export

        return export(pipeline=self, directory=directory)

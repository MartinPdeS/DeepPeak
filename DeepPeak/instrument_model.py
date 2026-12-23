"""Instrument-specific waveform training and empirical response fitting."""

from dataclasses import dataclass, field
from functools import cached_property
from pathlib import Path
import numpy as np
from scipy.optimize import least_squares, nnls
from scipy.signal import fftconvolve
from scipy.special import expit
from .core.acquisition import magnitude
from .events import Events
from .waveforms import WaveformResult, _read_peaks

_RATIO = 0.26


def _forward(*, features, parameters):
    """Keep the same smooth hidden activations for training and inference."""
    layers = [features]
    derivatives = []
    for weight, bias in parameters[:-1]:
        linear = layers[-1] @ weight + bias
        gate = expit(linear)
        layers.append(linear * gate)
        derivatives.append(gate * (1 + linear * (1 - gate)))
    weight, bias = parameters[-1]
    return layers[-1] @ weight + bias, layers, derivatives


@dataclass(frozen=True, kw_only=True)
class InstrumentModel:
    """Trained local neural waveform estimator with a frozen instrument response.

    Use :meth:`DeepPeak.Instrument.train` or :meth:`load` to construct a model.
    Response offsets are integer samples relative to the calibration alignment
    center. Heights use the same calibration convention as the isolated controls.
    """

    sampling_rate: float
    unit: str | None
    sigma: float
    scale: float
    baseline: float
    noise_std: float
    n_signals: int
    seed: int
    response: np.ndarray = field(repr=False)
    projection: np.ndarray = field(repr=False)
    parameters: tuple = field(repr=False)
    name = "instrument"
    target_ratio = _RATIO

    def __post_init__(self):
        if not np.isfinite([self.sampling_rate, self.sigma, self.scale, self.baseline, self.noise_std]).all() or min(self.sampling_rate, self.scale, self.sigma) <= 0 or self.noise_std < 0:
            raise ValueError("Invalid acquisition scales.")
        if self.response.ndim != 1 or self.response.size % 2 != 1 or self.response.size < 5 or self.projection.shape != (2 * int(np.ceil(5 * self.sigma)) + 1, 16):
            raise ValueError("Invalid response or projection shape.")
        arrays = [self.response, self.projection]
        if len(self.parameters) != 5:
            raise ValueError("Expected five affine layers.")
        for (weight, bias), inputs, outputs in zip(self.parameters, [16, 96, 96, 96, 96], [96, 96, 96, 96, 2]):
            if weight.shape != (inputs, outputs) or bias.shape != (outputs,):
                raise ValueError("Invalid layer shape.")
            arrays.extend((weight, bias))
        for array in arrays:
            if not np.isfinite(array).all():
                raise ValueError("Invalid model coefficients.")
            array.setflags(write=False)

    @classmethod
    def _train(cls, *, calibration, n_signals, seed):
        """Draw independent local windows from the frozen measured template."""
        if type(n_signals) is not int or n_signals < 4096 or type(seed) is not int or seed < 0:
            raise ValueError("Use at least 4096 training windows and a nonnegative integer seed.")
        rng = np.random.default_rng(seed)
        sigma = float(calibration.sigma)
        if not 2 <= sigma <= 64:
            raise ValueError("Use an isolated-pulse sigma of 2 to 64 samples.")
        scale = float(np.percentile(calibration.heights, 90))
        rms = calibration.noise_rms / scale
        response = calibration.response.copy()
        offsets = np.arange(response.size) - response.size // 2
        radius = int(np.ceil(5 * sigma))
        samples = np.arange(-radius, radius + 1)
        # Fractional shifts are linear combinations of adjacent integer shifts.
        span = 2 * radius
        shifts = np.arange(-span, span + 1)
        templates = np.interp(samples[None, :] - shifts[:, None], offsets, response, left=0, right=0)
        _, singular, right = np.linalg.svd(templates, full_matrices=False)
        projection = (right[:16].T / np.maximum(singular[:16] / np.sqrt(len(shifts)), 0.065)).astype(np.float32)
        dictionary = templates @ projection
        # Apply the measured baseline spectrum before reducing noise to feature space.
        frequency = np.fft.rfftfreq(len(samples), 1 / calibration.sampling_rate)
        density = np.interp(frequency, calibration.frequency, calibration.noise_psd)
        if not density.any():
            density = np.ones_like(density)
        gain = np.sqrt(density * len(samples) / (2 * density.sum() - density[0]))
        colored = np.fft.irfft(np.fft.rfft(projection, axis=0) * gain[:, None], n=len(samples), axis=0)
        noise_factor = np.linalg.cholesky(colored.T @ colored + 1e-8 * np.eye(16)).T
        parameters = []
        for inputs, outputs in zip([16, 96, 96, 96, 96], [96, 96, 96, 96, 2]):
            parameters.append((rng.normal(0, np.sqrt(1.7 / inputs), (inputs, outputs)).astype(np.float32), np.zeros(outputs, np.float32)))
        first = [np.zeros_like(p) for layer in parameters for p in layer]
        second = [p.copy() for p in first]
        batch = 192
        for step, begin in enumerate(range(0, n_signals, batch), 1):
            count = min(batch, n_signals - begin)
            number = rng.choice(4, size=count, p=[0.09, 0.31, 0.48, 0.12])
            locations = rng.uniform(-0.7, 0.7, (count, 1)) + np.column_stack([np.zeros(count), rng.choice([-1, 1], count) * rng.uniform(0.55, 3.8, count), rng.uniform(-4, 4, count)])
            distant = rng.random(count) < 0.26
            locations[distant] = rng.uniform(-6, 6, (distant.sum(), 3))
            levels = rng.uniform(0.25, 1.35, (count, 3)) * (np.arange(3) < number[:, None])
            levels[rng.random(count) < 0.2, 0] *= 0.4
            index = locations * sigma + span
            lower = index.astype(int)
            fraction = (index - lower)[:, :, None]
            features = np.sum((dictionary[lower] * (1 - fraction) + dictionary[lower + 1] * fraction) * levels[:, :, None], axis=1)
            features += rng.normal(size=(count, 16)) @ noise_factor * max(rms, 0.002) * rng.uniform(0.65, 1.4, (count, 1))
            target = np.sum(levels * np.exp(-0.5 * (locations / _RATIO) ** 2), axis=1)
            output, layers, derivatives = _forward(features=features.astype(np.float32), parameters=parameters)
            error = output[:, 0] - target
            gradient = np.column_stack([error / (1 + 16 * error**2), 0.02 * ((output[:, 1] > abs(error)) - 0.9)]).astype(np.float32) / count
            rate = 0.0017 * (0.035 + 0.965 * np.cos(0.5 * np.pi * begin / n_signals) ** 2) * np.sqrt(1 - 0.999**step) / (1 - 0.9**step)
            for i in reversed(range(len(parameters))):
                weight, bias = parameters[i]
                gradients = (layers[i].T @ gradient, gradient.sum(axis=0))
                if i:
                    gradient = (gradient @ weight.T) * derivatives[i - 1]
                for j, (parameter, delta) in enumerate(zip((weight, bias), gradients), start=2 * i):
                    first[j] *= 0.9
                    first[j] += 0.1 * delta
                    second[j] *= 0.999
                    second[j] += 0.001 * delta**2
                    parameter -= rate * first[j] / (np.sqrt(second[j]) + 1e-8)
        return cls(sampling_rate=calibration.sampling_rate, unit=calibration.unit, sigma=sigma, scale=scale, baseline=float(np.median(calibration.background)), noise_std=calibration.noise_rms, n_signals=n_signals, seed=seed, response=response, projection=projection, parameters=tuple(parameters))

    def save(self, path):
        """Store coefficients, measured response and acquisition metadata as an NPZ file."""
        arrays = {f"{kind}{i}": value for i, layer in enumerate(self.parameters) for kind, value in zip(("w", "b"), layer)}
        with Path(path).open("wb") as stream:
            np.savez(
                stream,
                format="deeppeak.instrument.1",
                unit=self.unit or "",
                sampling_rate=self.sampling_rate,
                sigma=self.sigma,
                scale=self.scale,
                baseline=self.baseline,
                noise_std=self.noise_std,
                n_signals=self.n_signals,
                seed=str(self.seed),
                response=self.response,
                projection=self.projection,
                **arrays,
            )

    @classmethod
    def load(cls, path):
        """Restore a complete instrument model from a saved NPZ file without pickle."""
        with np.load(path, allow_pickle=False) as data:
            if str(data["format"]) != "deeppeak.instrument.1":
                raise ValueError("Unknown instrument model format.")
            return cls(
                sampling_rate=float(data["sampling_rate"]),
                unit=str(data["unit"]) or None,
                sigma=float(data["sigma"]),
                scale=float(data["scale"]),
                baseline=float(data["baseline"]),
                noise_std=float(data["noise_std"]),
                n_signals=int(data["n_signals"]),
                seed=int(str(data["seed"])),
                response=data["response"],
                projection=data["projection"],
                parameters=tuple((data[f"w{i}"], data[f"b{i}"]) for i in range(5)),
            )

    def deconvolve(self, trace):
        """Apply the trained waveform network at every original sample.

        Parameters
        ----------
        trace : Trace
            Measurement with calibration sampling rate and amplitude units.

        Returns
        -------
        InstrumentResult
            Neural samples above pedestal and optional fitted event readout.
        """
        if trace.sampling_rate is None or not np.isclose(trace.dx * self.sampling_rate, 1):
            raise ValueError("Measurement and calibration sampling rates disagree.")
        if self.unit != trace.metadata.get("signal_unit"):
            raise ValueError("Measurement and calibration signal units disagree.")
        if not len(trace.signal) or not np.isfinite(trace.signal).all():
            raise ValueError("Use a nonempty finite measurement.")
        radius = len(self.projection) // 2
        signal = ((trace.signal - self.baseline) / self.scale).astype(np.float32)
        windows = np.lib.stride_tricks.sliding_window_view(np.pad(signal, radius), 2 * radius + 1)
        predictions = np.empty((len(signal), 2))
        for start in range(0, len(signal), 2048):
            batch = windows[start : start + 2048]
            features = np.ascontiguousarray(batch) @ self.projection
            predictions[start : start + len(batch)] = _forward(features=features, parameters=self.parameters)[0]
        waveform, errors = np.maximum(predictions, 0).T * self.scale
        return InstrumentResult(trace=trace, output=waveform, scale=self.scale, sigma=self.sigma, baseline=self.baseline, model=self.name, target_ratio=self.target_ratio, estimator=self, errors=errors)

    def detect(self, trace):
        """Return empirical response fits for detected waveform maxima."""
        return self.deconvolve(trace).events


@dataclass(kw_only=True)
class InstrumentResult(WaveformResult):
    """Sample-aligned neural waveform with optional joint empirical pulse fits."""

    estimator: InstrumentModel = field(repr=False)
    errors: np.ndarray = field(repr=False)

    @property
    def uncertainty(self):
        """Learned absolute sample error quantile in input units, targeting 90%."""
        return self._quantity(self.errors)

    @property
    def ambiguity(self):
        """Only fitted events have ambiguity flags for this network."""
        return np.full_like(self.output, np.nan)

    @cached_property
    def reconvolved(self):
        """Apply a regularized transfer from the narrow target to the empirical shape."""
        radius = len(self.estimator.projection) // 2
        grid = np.arange(-radius, radius + 1)
        response = self.estimator.response
        shape = np.interp(grid, np.arange(len(response)) - len(response) // 2, response, left=0, right=0)
        target = np.exp(-0.5 * (grid / (self.sigma * self.target_ratio)) ** 2)
        source = np.fft.rfft(np.fft.ifftshift(target))
        transfer = np.fft.rfft(np.fft.ifftshift(shape)) * source.conj() / (abs(source) ** 2 + 1e-4 * abs(source[0]) ** 2)
        kernel = np.fft.fftshift(np.fft.irfft(transfer, n=len(grid)))
        return self._quantity(self.baseline + fftconvolve(self.output, kernel, mode="same"))

    @property
    def diagnostics(self):
        """Relative forward residual RMS and the network's half-window in samples."""
        residual = getattr(self.residual, "magnitude", self.residual)
        return dict(model=self.model, sigma_samples=self.sigma, residual_rms=float(np.mean(residual**2) ** 0.5 / self.scale), edge_samples=len(self.estimator.projection) // 2)

    @cached_property
    def _fit(self):
        """Cache the default event table and its timing errors together."""
        return self._measure(threshold=None, prominence=None, interpolate=True)

    @property
    def events(self):
        """Continuous empirical response fits for the default neural maxima."""
        return self._fit[0]

    @property
    def timing_uncertainty(self):
        """Local timing standard errors in samples aligned with the default events."""
        return self._fit[1]

    def detect(self, *, threshold=None, prominence=None, interpolate=True):
        """Fit neighboring positive pulses together using the frozen response.

        Parameters
        ----------
        threshold, prominence : float or quantity, optional
            Minimum neural peak and prominence in signal units. Defaults
            are 8% and 3.5% of the calibration reference height.
        interpolate : bool
            Refine continuous centers and heights. False returns raw maxima.

        Returns
        -------
        Events
            Fitted heights and approximate local height standard errors in
            signal units. Errors condition on the selected count and fixed
            template, assuming white noise. Unavailable errors are NaN.
        """
        return self._measure(threshold=threshold, prominence=prominence, interpolate=interpolate)[0]

    def _measure(self, *, threshold, prominence, interpolate):
        """Fit continuous centers and estimate conditional standard errors."""
        unit = self.estimator.unit
        minimum = 0.08 * self.scale if threshold is None else magnitude(threshold, unit=unit)
        contrast = 0.035 * self.scale if prominence is None else magnitude(prominence, unit=unit)
        if min(minimum, contrast) < 0:
            raise ValueError("Use nonnegative thresholds.")
        _, times, heights = _read_peaks(values=self.output, height=minimum, prominence=contrast, interpolate=interpolate)
        errors = np.full(len(times), np.nan)
        timing_errors = errors.copy()
        keep = np.ones(len(times), bool)
        ambiguous = np.ones(len(times), bool)
        template = self.estimator.response
        radius = len(template) // 2
        offsets = np.arange(-radius - 1, radius + 2)
        profile = np.pad(template, 1)
        if interpolate and len(times):
            for indices in np.split(np.arange(len(times)), np.flatnonzero(np.diff(times) > 2 * (radius + 1)) + 1):
                count = len(indices)
                if count > 12:
                    continue
                initial = times[indices]
                samples = np.arange(max(0, int(initial[0]) - radius - 1), min(len(self.output), int(initial[-1]) + radius + 3))
                observed = (self.trace.signal[samples] - self.baseline) / self.scale

                def design(centers):
                    """Evaluate the frozen response at continuous candidate centers."""
                    return np.interp(samples[:, None] - centers, offsets, profile, left=0, right=0)

                def residual(parameters):
                    """Return the joint forward residual in reference heights."""
                    return design(parameters[:count]) @ parameters[count:] - observed

                # A neural maximum can be a sidelobe of the stronger pulse.
                # Drop unsupported candidates and refit the remaining group.
                while len(indices):
                    initial = times[indices]
                    count = len(indices)
                    levels = nnls(design(initial), observed)[0]
                    bounds = np.r_[0, (initial[1:] + initial[:-1]) / 2, len(self.output) - 1]
                    lower = np.r_[np.maximum(initial - 0.5 * self.sigma, bounds[:-1]), np.zeros(count)]
                    upper = np.r_[np.minimum(initial + 0.5 * self.sigma, bounds[1:]), np.full(count, np.inf)]
                    fit = least_squares(residual, np.r_[initial, levels], bounds=(lower, upper), max_nfev=75)
                    if not fit.success:
                        break
                    weak = fit.x[count:] * self.scale < minimum
                    if not weak.any():
                        break
                    keep[indices[weak]] = False
                    indices = indices[~weak]
                if not len(indices) or not fit.success or fit.active_mask.any():
                    continue
                times[indices] = fit.x[:count]
                heights[indices] = fit.x[count:] * self.scale
                _, singular, right = np.linalg.svd(fit.jac, full_matrices=False)
                if len(singular) < 2 * count or singular[-1] < 1e-8 * singular[0] or len(samples) <= 2 * count:
                    continue
                rms = max(self.estimator.noise_std / self.scale, np.sqrt(2 * fit.cost / (len(samples) - 2 * count)))
                std = np.linalg.norm(right.T / singular, axis=1) * rms
                timing_errors[indices] = std[:count]
                errors[indices] = std[count:] * self.scale
                ambiguous[indices] = (std[:count] > 1) | (errors[indices] > 0.1 * heights[indices]) | (times[indices] < radius) | (times[indices] >= len(self.output) - radius)
        return Events(
            positions=times[keep], amplitudes=heights[keep], widths=np.full(keep.sum(), self.sigma), confidence=np.full(keep.sum(), np.nan), uncertainty=errors[keep], ambiguous=ambiguous[keep], baseline=np.full(len(self.output), self.baseline), trace=self.trace, kernel=template
        ), timing_errors[keep]

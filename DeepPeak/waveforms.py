"""Waveform inference, offline diagnostics and calibration for positive pulses."""

from dataclasses import dataclass, field, replace
from functools import cached_property, lru_cache
from pathlib import Path
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks
from scipy.special import expit
from TypedUnit import ureg, validate_quantity
from .core.acquisition import magnitude, signal_magnitude
from .events import Events
from .fpga import DisconnectedLayer, Pipeline, V2_RATIO
from .kernels import Gaussian


def _features(*, signal, output, sigma, model):
    """Build identical local feature windows in offline training and inference."""
    columns = []
    for values in (signal, output):
        columns.extend(np.lib.stride_tricks.sliding_window_view(np.pad(values, 6), 13).T)
    return np.column_stack([*columns, np.full(len(signal), sigma - 5), np.full(len(signal), model == "tiny"), np.full(len(signal), model == "xl")])


@lru_cache(maxsize=2)
def _head(*, v2):
    """Load the small inference head on demand."""
    name = "v2-diagnostics.npz" if v2 else "diagnostics.npz"
    with np.load(Path(__file__).parent / "weights" / name) as archive:
        return tuple(archive.values())


@dataclass(frozen=True, kw_only=True)
class Calibration:
    """Independent pulse measurements in samples and native signal units.

    Use :meth:`from_pulses` with isolated, baseline-to-baseline references.
    Instrument.train uses the empirical shape and noise spectrum for training.
    Pretrained Gaussian models use the common width.
    """

    sampling_rate: float
    sigma: float
    widths: np.ndarray
    heights: np.ndarray
    background: np.ndarray
    response: np.ndarray
    noise_psd: np.ndarray
    frequency: np.ndarray
    noise_rms: float
    asymmetry: float
    unit: str | None

    @classmethod
    def from_trace(cls, *, trace):
        """Estimate calibration from a continuous reference acquisition.

        Parameters
        ----------
        trace : Trace
            Uniform positive pulses with quiet gaps and a known sample rate.

        Returns
        -------
        Calibration
            Robust Gaussian fits in acquisition units. Unresolved blends
            indistinguishable from singles can bias the inferred width.
        """
        values = np.asarray(trace.signal, float)
        if trace.sampling_rate is None or values.size < 32 or not np.isfinite(values).all():
            raise ValueError("Provide a finite calibration trace with a sampling rate.")
        noise = _noise_rms(values=values)
        peaks, properties = find_peaks(values, prominence=max(9 * noise, 0.04 * np.ptp(values)), width=3)
        if peaks.size < 3:
            raise ValueError("Need at least three isolated positive pulses.")
        widths = properties["widths"] / 2.355
        width = np.median(widths)
        radius = int(np.ceil(5 * width))
        gaps = np.diff(np.r_[-1, peaks, len(values)])
        keep = (np.minimum(gaps[:-1], gaps[1:]) > radius) & (abs(widths - width) < 0.3 * width)
        if keep.sum() < 3:
            raise ValueError("Need at least three isolated positive pulses.")
        windows = values[peaks[keep, None] + np.arange(-radius, radius + 1)]
        unit = trace.metadata.get("signal_unit")
        return cls.from_pulses(signals=windows * ureg.Unit(unit) if unit else windows, sampling_rate=ureg.Hz / trace.dx)

    @property
    def sigma_uncertainty(self):
        """Approximate standard error of median width in samples for independent Gaussian scatter."""
        return 1.858 * np.median(abs(self.widths - self.sigma)) / np.sqrt(len(self.widths))

    @property
    def baseline_drift(self):
        """Robust baseline range in signal units between the fifth and 95th percentiles."""
        return float(np.ptp(np.percentile(self.background, [5, 95])))

    def changed(self, *, reference, tolerance=0.05):
        """Flag a relative width shift above tolerance and three combined standard errors."""
        if tolerance < 0 or not np.isfinite(tolerance) or not np.isclose(reference.sampling_rate, self.sampling_rate):
            raise ValueError("Use matching sample rates and a finite nonnegative tolerance.")
        return abs(self.sigma - reference.sigma) > max(reference.sigma * tolerance, 3 * np.hypot(self.sigma_uncertainty, reference.sigma_uncertainty))

    @classmethod
    def from_pulses(cls, *, signals, sampling_rate):
        """Fit one Gaussian per isolated reference and align normalized shapes.

        Parameters
        ----------
        signals : array_like or quantity
            Shape (pulses, samples). Use at least three independent controls.
        sampling_rate : float or quantity
            Rate in Hz shared by all controls and subsequent traces.

        Returns
        -------
        Calibration
            Widths in samples, heights and baselines in storage units,
            one-sided baseline noise power density per Hz.
        """
        from scipy.signal import periodogram
        from .detection.width import fit_gaussians

        if hasattr(signals, "units"):
            validate_quantity(sampling_rate, unit="Hz", name="sampling_rate", scalar=True, positive=True, registry=ureg)
        rate = magnitude(sampling_rate, unit="Hz")
        if rate <= 0:
            raise ValueError("Sampling rate must be positive.")
        if hasattr(signals, "to_base_units"):
            signals = signals.to("volt") if signals.check("[electric_potential]") else signals.to_base_units()
        unit = str(signals.units) if hasattr(signals, "units") else None
        values = np.asarray(getattr(signals, "magnitude", signals))
        sigma = Gaussian.from_isolated(signals=values).sigma
        grid = np.arange(values.shape[1])
        half = int(np.ceil(3 * sigma))
        offsets = np.arange(-half, half + 1)
        accepted, shapes, edges = [], [], []
        for row in values.astype(float):
            fit = fit_gaussians(samples=grid, observed=row, centers=np.array([row.argmax()]), sigma=sigma, bounds=(0.5, len(row) / 3))
            center, height, width, base = fit.x
            if not fit.success or fit.active_mask.any() or min(center, len(row) - 1 - center) < 3 * width or height <= 0 or np.sqrt(2 * fit.cost / len(row)) > 0.12 * height:
                continue
            accepted.append((height, width, base))
            shapes.append(np.interp(center + offsets, grid, (row - base) / height, left=0, right=0))
            edge = max(2, len(row) // 10)
            edges.extend([row[:edge], row[-edge:]])
        if len(accepted) < 3 or len(accepted) * 2 <= len(values):
            raise ValueError("Insufficient independent isolated pulses.")
        heights, widths, background = np.array(accepted).T
        frequency, spectra = periodogram(edges, fs=rate)
        response = np.median(shapes, axis=0)
        asymmetry = (response[half + 1 :].sum() - response[:half].sum()) / response.sum()
        return cls(sampling_rate=rate, sigma=float(np.median(widths)), heights=heights, widths=widths, background=background, response=response, frequency=frequency, noise_psd=spectra.mean(0), noise_rms=float(np.mean(np.var(edges, axis=1, ddof=1)) ** 0.5), asymmetry=float(asymmetry), unit=unit)

    @property
    def diagnostics(self):
        """Describe drift and amplitude dependence across accepted control pulses."""
        return dict(width_cv=float(np.std(self.widths) / self.sigma), width_height_correlation=float(np.corrcoef(self.widths, self.heights)[0, 1]) if np.ptp(self.widths) and np.ptp(self.heights) else np.nan, baseline_drift=self.baseline_drift, asymmetry=self.asymmetry, noise_rms=self.noise_rms)

    def plot(self):
        """Return a figure of response, spread, background and noise density."""
        import matplotlib.pyplot as plt

        figure, axes = plt.subplots(2, 2, constrained_layout=True)
        axes[0, 0].plot(np.arange(len(self.response)) - len(self.response) // 2, self.response)
        axes[0, 0].set(xlabel="Offset (samples)", ylabel="Normalized response")
        axes[0, 1].scatter(self.widths, self.heights)
        axes[0, 1].set(xlabel="Width σ (samples)", ylabel=f"Height ({self.unit or 'a.u.'})")
        axes[1, 0].plot(self.background, ".")
        axes[1, 0].set(xlabel="Reference", ylabel=f"Baseline ({self.unit or 'a.u.'})")
        axes[1, 1].plot(self.frequency, self.noise_psd)
        axes[1, 1].set(xlabel="Frequency (Hz)", ylabel=f"Noise ({self.unit or 'a.u.'}²/Hz)")
        return figure


def _noise_rms(*, values):
    """Estimate white RMS from the MAD of second differences along the sample axis."""
    differences = np.diff(values, n=2)
    return np.median(abs(differences - np.median(differences, axis=-1, keepdims=True)), axis=-1) / 1.652


def _read_peaks(*, values, height, prominence, interpolate):
    """Read candidate maxima, optionally refining strict peaks on their local parabola."""
    indices = find_peaks(values, height=height, prominence=prominence)[0]
    positions = indices.astype(float)
    amplitudes = values[indices].astype(float)
    if interpolate:
        left, right = values[indices - 1], values[indices + 1]
        strict = (amplitudes > left) & (amplitudes > right)
        curvature = (amplitudes - left) + (amplitudes - right)
        delta = np.divide(right - left, 2 * curvature, out=np.zeros_like(positions), where=strict)
        positions += delta
        amplitudes += 0.25 * delta * (right - left)
    return indices, positions, amplitudes


@dataclass(kw_only=True)
class WaveformResult:
    """Aligned waveform and optional diagnostics in the input storage unit.

    The empirical error band and ambiguity score are offline estimates trained
    on simulated records. They do not establish experimental coverage.
    """

    trace: object
    output: np.ndarray
    sigma: float
    scale: float
    baseline: float
    model: str
    target_ratio: float = 0.3

    heads: dict | None = None

    @property
    def high_resolution(self):
        """Literal multi-output CNN estimate at 0.18 times the input sigma, in signal units."""
        if not self.heads or "high_resolution" not in self.heads:
            raise ValueError("Multiple outputs require WaveformV3 or WaveformV4.")
        return self._quantity(self.heads["high_resolution"])

    @property
    def high_fidelity(self):
        """Literal multi-output CNN estimate at 0.35 times the input sigma, in signal units."""
        if not self.heads or "high_fidelity" not in self.heads:
            raise ValueError("Multiple outputs require WaveformV3 or WaveformV4.")
        return self._quantity(self.heads["high_fidelity"])

    @property
    def amplitude(self):
        """Local height prediction in signal units, meaningful only near pulse centers."""
        if self.heads is None:
            raise ValueError("Amplitude head requires WaveformV3 or WaveformV4.")
        return self._quantity(self.heads["amplitude"])

    @property
    def local_width(self):
        """Local width estimate in samples, meaningful only near pulse centers."""
        if not self.heads or "width_ratio" not in self.heads:
            raise ValueError("Local widths require V4 or Scientific.")
        return self.heads["width_ratio"] * self.sigma

    @property
    def reconstructed(self):
        """Forward prediction on the acquisition grid including the pedestal."""
        return self.reconvolved

    def _quantity(self, values):
        """Attach the acquisition unit without changing the sample grid."""
        unit = self.trace.metadata.get("signal_unit")
        return values * ureg.Unit(unit) if unit else values

    @property
    def signal(self):
        """Original input including its pedestal."""
        return self.trace.values

    @property
    def deconvolved(self):
        """Return the sharpened samples above baseline."""
        return self._quantity(self.output)

    @cached_property
    def reconvolved(self):
        """Nominal Gaussian forward response with original pedestal restored."""
        return self._quantity(self.baseline + gaussian_filter1d(self.output, self.sigma * np.sqrt(1 - self.target_ratio**2), mode="constant") / self.target_ratio)

    @property
    def residual(self):
        """Input minus reconvolution, sample by sample."""
        return self.signal - self.reconvolved

    @cached_property
    def _estimates(self):
        if self.model == "sparse":
            raise ValueError("The learned diagnostics apply only to CNN output.")
        features = _features(signal=(self.trace.signal - self.baseline) / self.scale, output=self.output / self.scale, sigma=self.sigma, model=self.model)
        weights = _head(v2=self.model == "v2")
        for i in (0, 2):
            features = np.maximum(0, features @ weights[i] + weights[i + 1])
        return features @ weights[4] + weights[5]

    @property
    def uncertainty(self):
        """Estimated 90th percentile of absolute sample error in signal units."""
        if self.heads is not None:
            return self._quantity(self.heads["uncertainty"])
        return self._quantity(self.scale * np.logaddexp(0, self._estimates[:, 0]))

    @property
    def ambiguity(self):
        """Nearby doublet score, unavailable (NaN) for V3 and V4."""
        if self.heads is not None:
            return np.full_like(self.output, np.nan)
        return expit(self._estimates[:, 1])

    @property
    def confidence(self):
        """Complement of the ambiguity score, not a probability of correctness."""
        return 1 - self.ambiguity

    @property
    def diagnostics(self):
        """Return normalized forward error and maximum output in reference units."""
        residual = self.residual
        values = getattr(residual, "magnitude", residual)
        edge = 10 if self.model.endswith("-nano") else 23
        if self.sigma > 6 and self.heads is not None:
            edge = 17 if self.model.endswith("-nano") else 38
        return dict(model=self.model, sigma_samples=self.sigma, residual_rms=float(np.mean(values**2) ** 0.5 / self.scale), max_relative_height=float(self.output.max() / self.scale), exceeds_training_height=bool(self.output.max() > 1.32 * self.scale), edge_samples=edge)

    def detect(self, *, threshold=None, prominence=None, interpolate=True):
        """Extract sample maxima with height and prominence in trace units.

        Parameters
        ----------
        threshold, prominence : float or quantity, optional
            Minimum height and prominence. Height defaults to 20 percent
            of the reference. CNN prominence defaults to half the estimated
            noise RMS from second differences, capped at the height.
        interpolate : bool
            Refine strict maxima with a three-sample parabolic fit. This
            leaves candidate selection, flat tops and raw samples unchanged.

        Returns
        -------
        Events
            Fractional sample positions and heights in input units.
            Close neighbours can bias interpolation. V3 and V4 use the height
            head at the selected sample, independent of timing refinement.
        """
        unit = self.trace.metadata.get("signal_unit")
        height = 0.2 * self.scale if threshold is None else signal_magnitude(threshold, unit=unit, name="threshold")
        contrast = height
        if prominence is not None:
            contrast = signal_magnitude(prominence, unit=unit, name="prominence")
        elif self.model != "sparse" and self.output.size >= 3:
            contrast = min(height, 0.5 * _noise_rms(values=self.trace.signal))
        if min(height, contrast) < 0:
            raise ValueError("Thresholds must be nonnegative.")
        peaks, positions, amplitudes = _read_peaks(values=self.output, height=height, prominence=contrast, interpolate=interpolate)
        if self.heads is not None:
            amplitudes = self.heads["amplitude"][peaks]
        if self.model == "sparse":
            scores = errors = np.full(len(peaks), np.nan)
        else:
            scores = self.confidence[peaks]
            # Events.scales is a standard error for fitted heights. The
            # sample-wise quantile is deliberately kept on the waveform.
            errors = np.full(len(peaks), np.nan)
        return Events(positions=positions, amplitudes=amplitudes, widths=self.local_width[peaks] if self.model.startswith("v4-") else np.full(len(peaks), self.sigma), confidence=scores, uncertainty=errors, ambiguous=scores < 0.5, baseline=np.full(len(self.output), self.baseline), trace=self.trace)

    @property
    def events(self):
        """Extract events only when requested, using default thresholds."""
        return self.detect()

    def _panel(self, *, kind):
        """Plot aligned outputs on the original integer sample grid."""
        import matplotlib.pyplot as plt

        figure, axis = plt.subplots(figsize=(10, 3.5), layout="constrained")
        grid = np.arange(len(self.output))
        if kind == "Residual":
            axis.plot(grid, self.trace.signal - getattr(self.reconstructed, "magnitude", self.reconstructed), label=kind, color="#00746a")
            axis.axhline(0, color="gray", lw=0.8)
        else:
            axis.plot(grid, self.output, label="Deconvolved", color="#52389c")
            if kind == "Events":
                events = self.events
                axis.scatter(events.positions, events.heights, color="#cf5524", label="Estimated heights")
            elif kind == "Uncertainty":
                band = self.uncertainty
                error = getattr(band, "magnitude", band)
                axis.fill_between(grid, np.maximum(0, self.output - error), self.output + error, alpha=0.22, label="Estimated 90% band")
            else:
                axis.plot(grid, self.trace.signal - getattr(self.baseline, "magnitude", self.baseline), label="Input above baseline", alpha=0.7)
        axis.set(xlabel="Sample", ylabel=self.trace.metadata.get("signal_unit", "a.u."))
        axis.legend(frameon=False)
        return figure

    def plot_deconvolution(self):
        """Compare raw input and direct output above baseline."""
        return self._panel(kind="Deconvolution")

    def plot_residuals(self):
        """Show input minus nominal Gaussian forward prediction."""
        return self._panel(kind="Residual")

    def plot_events(self):
        """Overlay detected heights on the output waveform."""
        return self._panel(kind="Events")

    def plot_uncertainty(self):
        """Show the empirical absolute error band on the main output."""
        return self._panel(kind="Uncertainty")

    def plot(self, *, show_uncertainty=False):
        """Return a figure with raw data, waveform, forward check and residual."""
        import matplotlib.pyplot as plt

        figure, axes = plt.subplots(3, 1, figsize=(11, 6), sharex=True, constrained_layout=True)
        time = self.trace.time
        x = time.m_as("us") if hasattr(time, "units") else time
        unit = self.trace.metadata.get("signal_unit", "a.u.")
        restored = self.reconvolved
        forward = getattr(restored, "magnitude", restored)
        axes[0].plot(x, self.trace.signal, color="#193353", label="Measured")
        axes[0].plot(x, forward, "--", color="#ce5416", label="Reconvolution")
        axes[1].plot(x, self.output, color="#6437b6", label=self.model + (" rendered events" if self.model == "sparse" else " CNN output"))
        if show_uncertainty:
            band = self.uncertainty
            error = getattr(band, "magnitude", band)
            axes[1].fill_between(x, np.maximum(0, self.output - error), self.output + error, alpha=0.2, color="#6437b6", label="Estimated error band")
        axes[2].plot(x, self.trace.signal - forward, color="#098479", label="Residual")
        for axis in axes:
            axis.set_ylabel(unit)
            axis.legend(loc="upper right", ncols=2, frameon=False)
            axis.spines[["top", "right"]].set_visible(False)
        axes[-1].set_xlabel("Time (µs)" if hasattr(time, "units") else "Coordinate")
        return figure


@lru_cache(maxsize=32)
def _core(*, model, width, weights=None, noise_ratio=None, weight_bits=8, prune=0, arithmetic="uniform"):
    """Reuse immutable inference coefficients across independent traces."""
    return Pipeline(model=model, sigma=width, weights=weights, noise_ratio=noise_ratio, weight_bits=weight_bits, prune=prune, arithmetic=arithmetic)


@dataclass(frozen=True, kw_only=True)
class Waveform:
    """Pretrained fixed-point network with width conditioning.

    Parameters
    ----------
    amplitude : scalar or quantity
        Reference height in storage units. Maps to 4096 counts.
    sigma : scalar or quantity
        Gaussian input width in samples or time. Native range 4 to 6 samples.
    baseline : scalar or quantity
        Constant background in storage units.
    noise_std : scalar or quantity, optional
        Measured white noise RMS in the same units as amplitude.
    sampling_rate : scalar or quantity, optional
        Rate in Hz for physical widths and hardware conversion.
    """

    amplitude: object = 1.0
    sigma: object = 5.0
    baseline: object = 0.0
    sampling_rate: object = None
    noise_std: object = None
    arithmetic = "uniform"
    clock_frequency = 125e6
    weight_bits = 8
    prune = 0
    coefficients = None
    name = "standard"
    target_ratio = 0.3

    @classmethod
    def from_calibration(cls, *, calibration, use_noise=False):
        """Use median pedestal and width, and the 90th reference height percentile."""
        unit = ureg.Unit(calibration.unit) if calibration.unit else 1
        return cls(
            noise_std=calibration.noise_rms * unit if use_noise else None,
            amplitude=np.percentile(calibration.heights, 90) * unit,
            sigma=calibration.sigma,
            baseline=np.median(calibration.background) * unit,
            sampling_rate=calibration.sampling_rate * ureg.Hz if calibration.unit else calibration.sampling_rate,
        )

    def deconvolve(self, trace):
        """Infer one sharpened amplitude per original sample.

        Parameters
        ----------
        trace : DeepPeak.Trace
            Uniformly sampled input in compatible units.

        Returns
        -------
        WaveformResult
            Direct integer CNN output scaled to storage units, or a rendered
            classical reference for Sparse. No network delay remains.
        """
        unit = trace.metadata.get("signal_unit")
        scale = signal_magnitude(self.amplitude, unit=unit, name="amplitude")
        baseline = signal_magnitude(self.baseline, unit=unit, name="baseline")
        width = trace.samples(self.sigma)
        if scale <= 0 or width <= 0 or not np.isfinite(trace.signal).all():
            raise ValueError("Expected finite data, positive amplitude and width.")
        if unit and self.sampling_rate is not None:
            validate_quantity(self.sampling_rate, unit="Hz", name="sampling_rate", registry=ureg, scalar=True, positive=True)
        if self.sampling_rate is not None and (trace.metadata.get("time_unit") != "s" or not np.isclose(trace.dx * magnitude(self.sampling_rate, unit="Hz"), 1)):
            raise ValueError("Trace and calibration sampling rates disagree.")
        heads = None
        if self.name == "sparse":
            from .detectors import Sparse as Locator

            events = trace.detect(Locator(kernel=Gaussian(sigma=width)))
            output = np.zeros_like(trace.signal)
            for position, height in zip(events.positions, events.heights):
                start, stop = max(0, int(position - 3 * width)), min(trace.n_samples, int(position + 3 * width) + 1)
                output[start:stop] += height * np.exp(-0.5 * ((np.arange(start, stop) - position) / (self.target_ratio * width)) ** 2)
        else:
            noise = None if self.noise_std is None else signal_magnitude(self.noise_std, unit=unit, name="noise_std") / scale
            core = _core(model=self.name, width=width, weights=self.coefficients, noise_ratio=noise, arithmetic=self.arithmetic, weight_bits=self.weight_bits, prune=self.prune)
            adc = np.floor((trace.signal - baseline) * (4096 / scale) + 0.5)
            if np.any((adc < -32768) | (adc > 32767)):
                raise ValueError("Select a larger reference amplitude for signed 16-bit input.")
            streams = core.run(adc=adc.astype(np.int16))
            output = streams["waveform"][core.latency :] * (scale / 4096)
            if self.name.startswith(("v3-", "v4-")):
                heads = {key: value[core.latency :] * ((1 if key == "width_ratio" else scale) / 4096) for key, value in streams.items() if key not in ("valid", "index", "waveform")}
            width = core.sigma
        return WaveformResult(heads=heads, trace=trace, output=output, sigma=width, baseline=baseline, scale=scale, model=self.name, target_ratio=self.target_ratio)

    def detect(self, trace):
        """Use default sample maxima in existing event benchmarks."""
        from .core.types import Trace

        return self.deconvolve(trace if isinstance(trace, Trace) else Trace(signal=trace)).events

    def select_precision(self, *, adc, max_rmse, **settings):
        """Choose the sparsest core meeting a validation error budget.

        Parameters
        ----------
        adc : array_like
            Independent nonblank validation stream of signed ADC words.
        max_rmse : float
            Maximum RMS deviation from the full integer model in ADC counts.
        **settings : dict
            Shared clock, sampling rate or pedestal settings for all candidates.

        Returns
        -------
        DeepPeak.fpga.Pipeline
            Fewest nonzero coefficients, then lowest effective precision.
            Evaluate separately on held-out traces before deployment.
        """
        core = self.to_fpga(**settings)
        reference = core.run(adc=adc)["waveform"][core.latency :]
        if not reference.any() or not np.isfinite(max_rmse) or max_rmse < 0:
            raise ValueError("Provide nonblank controls and a nonnegative RMS budget.")
        candidates = []
        for bits in range(4, 9):
            for cutoff, channels in ((0, 0), (1, 0), (2, 0), (4, 0), (0, 1)):
                if channels and self.name.startswith(("v3-", "v4-")):
                    continue
                try:
                    candidate = self.to_fpga(weight_bits=bits, prune=cutoff, drop_channels=channels, **settings)
                except DisconnectedLayer:
                    continue
                result = candidate.run(adc=adc)["waveform"][candidate.latency :]
                if np.mean((result - reference) ** 2) <= max_rmse**2:
                    candidates.append(candidate)
        return min(candidates, key=lambda item: (item.resources["nonzero_products"], item.weight_bits))

    def to_fpga(self, *, input_bits=16, weight_bits=None, clock_frequency=None, baseline=None, sampling_rate=None, prune=None, drop_channels=0, max_latency=None, max_multipliers=None):
        """Build a fixed-latency core with a signed ADC pedestal in counts.

        Supply the sample rate in Hz for time-valued sigma. Physical voltages
        must map one reference amplitude to 4096 counts before the core.
        """
        if self.name == "sparse" or input_bits != 16:
            raise ValueError("FPGA export requires a CNN and signed 16-bit samples.")
        if sampling_rate is not None and self.sampling_rate is not None and not np.isclose(magnitude(sampling_rate, unit="Hz"), magnitude(self.sampling_rate, unit="Hz")):
            raise ValueError("Hardware and calibration sampling rates disagree.")
        width = self.sigma
        if hasattr(width, "to"):
            rate = self.sampling_rate if sampling_rate is None else sampling_rate
            if rate is None:
                raise ValueError("Supply the sampling rate to convert sigma to samples.")
            width = magnitude(width, unit="s") * magnitude(rate, unit="Hz")
        unit = getattr(self.amplitude, "units", None)
        scale = signal_magnitude(self.amplitude, unit=unit, name="amplitude")
        if scale <= 0:
            raise ValueError("Positive amplitude required.")
        if baseline is None:
            baseline = int(np.floor(signal_magnitude(self.baseline, unit=unit, name="baseline") * 4096 / scale + 0.5))
        noise = None if self.noise_std is None else signal_magnitude(self.noise_std, unit=unit, name="noise_std") / scale
        core = Pipeline(
            model=self.name,
            weights=self.coefficients,
            sigma=width,
            noise_ratio=noise,
            arithmetic=self.arithmetic,
            baseline=baseline,
            weight_bits=self.weight_bits if weight_bits is None else weight_bits,
            clock_frequency=self.clock_frequency if clock_frequency is None else clock_frequency,
            prune=self.prune if prune is None else prune,
            drop_channels=drop_channels,
        )
        for limit, value in ((max_latency, core.latency), (max_multipliers, core.resources["nonzero_products"])):
            if limit is not None and (type(limit) is not int or limit < value):
                raise ValueError("Selected core exceeds hardware limits. Use Optimizer to select a smaller profile.")
        return core


@dataclass(frozen=True, kw_only=True)
class WaveformV3(Waveform):
    """Five parallel fixed-point heads with offline gain and bias conditioning.

    Parameters
    ----------
    profile : str
        Choose nano, standard or precision. All accept sigma in [3,12]
        samples and RMS up to seven percent of the reference amplitude.
    """

    profile: str = "precision"
    arithmetic: str = "uniform"
    clock_frequency: object = 125e6
    weight_bits: int = 8
    prune: int = 0
    target_ratio = V2_RATIO

    @property
    def name(self):
        """Bundled FPGA archive identifier."""
        return f"v3-{self.profile}"

    @classmethod
    def from_calibration(cls, *, calibration, use_noise=True, profile="precision"):
        """Freeze gain, width, pedestal and optionally RMS from independent controls."""

        return replace(super().from_calibration(calibration=calibration, use_noise=use_noise), profile=profile)


@dataclass(frozen=True, kw_only=True)
class WaveformV4(WaveformV3):
    """Compressed waveform student with a sixth output for local pulse width.

    Parameters
    ----------
    profile : str
        Nano, standard or precision in lowercase. Width support is 3–12 samples.
    coefficients : bytes, optional
        Custom training archive. Leave unset for packaged weights.
    """

    coefficients: bytes | None = field(default=None, repr=False)

    @property
    def name(self):
        """FPGA archive identifier."""
        return f"v4-{self.profile}"

    @classmethod
    def train(cls, *, dataset, profile="precision", steps=1000, seed=483971, scientific_teacher=False):
        """Train on calibrated labelled windows using optional TensorFlow.

        Parameters
        ----------
        dataset : Dataset
            Training split returned by Instrument.simulate. Hold out entire
            acquisitions before calling this method.
        profile : str
            Hardware profile to train.
        steps, seed : int
            Adam updates and random sampling seed.
        scientific_teacher : bool
            Distill the offline Scientific Gaussian waveform into the first
            quantized output. Other targets and the RTL layout stay unchanged.

        Returns
        -------
        WaveformV4
            Calibrated model with in-memory weights ready for export.
        """
        from .training_v4 import fit

        calibration = dataset.metadata.get("calibration")
        if calibration is None:
            raise ValueError("Use a calibrated synthetic dataset.")
        model = cls.from_calibration(calibration=calibration, profile=profile)
        trained = replace(model, coefficients=fit(profile=profile, sigma=model.sigma, steps=steps, seed=seed, dataset=dataset, scientific_teacher=scientific_teacher))
        trained.to_fpga()
        return trained


class Model:
    """Select a bundled network by hardware profile and instrument calibration."""

    @staticmethod
    def pretrained(*, name="precision", instrument):
        """Build a calibrated Scientific, Streaming, V4 or V3 model."""
        if instrument.calibration is None:
            raise ValueError("Calibrate the instrument first.")
        if name in ("scientific", "streaming", "scientific-gaussian"):
            from .scientific import Scientific, Streaming

            if name == "streaming":
                return Streaming.from_calibration(calibration=instrument.calibration)
            return Scientific.from_calibration(calibration=instrument.calibration, response="gaussian" if name == "scientific-gaussian" else "adaptive")
        model = WaveformV3 if name.startswith("v3-") else WaveformV4
        profile = name.removeprefix("v3-").removeprefix("v4-")
        if profile not in ("nano", "standard", "precision"):
            raise ValueError("Unknown waveform profile.")
        return model.from_calibration(calibration=instrument.calibration, profile=profile)


class WaveformV2(Waveform):
    """Height-aware network trained on sub-sample arrivals and a narrower target."""

    name = "v2"
    target_ratio = V2_RATIO


class WaveformTiny(Waveform):
    """Five-channel network distilled from WaveformXL."""

    name = "tiny"


class WaveformXL(Waveform):
    """Sixteen-channel network for comparison against smaller cores."""

    name = "xl"


class Sparse(Waveform):
    """Classical reference rendered from fitted events at target width."""

    name = "sparse"


class Comparison(list):
    """Ordered results on one acquisition."""

    def plot(self):
        """Return a shared-axis figure comparing waveform outputs."""
        import matplotlib.pyplot as plt

        figure, axes = plt.subplots(len(self) + 1, 1, sharex=True, figsize=(10, 2 * (len(self) + 1)), constrained_layout=True)
        trace = self[0].trace
        x = np.arange(trace.n_samples)
        axes[0].plot(x, trace.signal, color="#183859")
        axes[0].set_ylabel("Input")
        for axis, result in zip(axes[1:], self):
            axis.plot(x, result.output, color="#6437b6")
            axis.set_ylabel(result.model)
        axes[-1].set_xlabel("Sample")
        figure.suptitle(f"Waveforms ({trace.metadata.get('signal_unit', 'a.u.')})")
        return figure


def compare(*, trace, models):
    """Run each supplied model on the same Trace and return a plottable Comparison."""
    results = Comparison(model.deconvolve(trace) for model in models)
    if not results:
        raise ValueError("Supply at least one model.")
    return results

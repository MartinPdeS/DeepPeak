"""Floating-point neural waveform reconstruction and streaming profile selection."""

from dataclasses import dataclass, replace
from functools import cached_property, lru_cache
from pathlib import Path
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.ndimage import gaussian_filter1d
from TypedUnit import ureg, validate_quantity
from ._scientific_network import LENGTH, RATIO, ITERATIONS, infer
from .core.acquisition import magnitude, signal_magnitude
from .events import Events
from ._doublet import GRID, estimate, CALIBRATION, trials as doublet_trials
from .waveforms import Calibration, Waveform, WaveformResult, WaveformV3, _noise_rms, _read_peaks


@lru_cache(maxsize=4)
def _load(*, backend, name):
    """Keep immutable model tensors on the selected inference device."""
    with np.load(Path(__file__).parent / "weights" / f"{name}.npz", allow_pickle=False) as archive:
        return {key: backend.asarray(value) if backend is np else backend.array(value) for key, value in archive.items()}


def _predict(*, values, rms, backend, phases, name):
    """Blend overlapping 64-sample predictions, discarding unreliable window edges."""
    xp = np
    if backend == "mlx":
        import mlx.core as xp
    parameters = _load(backend=xp, name=name)
    length = len(values)
    padded = np.pad(values, (LENGTH, LENGTH))
    windows = np.lib.stride_tricks.sliding_window_view(padded, LENGTH)
    offsets = (np.arange(phases) * 5) % 16
    starts = (np.arange(16, length + 48, 16)[:, None] + offsets).ravel()
    weight = np.zeros(LENGTH)
    weight[16:48] = np.sin(np.pi * (np.arange(32) + 0.5) / 32) ** 2
    total = np.zeros(len(padded))
    merged = np.zeros((11, len(padded)))
    for begin in range(0, len(starts), 256):
        positions = starts[begin : begin + 256]
        signal = xp.array(windows[positions], dtype=xp.float32)
        predictions = infer(xp=xp, parameters=parameters, signal=signal, noise=xp.full((len(positions), 1), rms, dtype=xp.float32))
        if xp is not np:
            xp.eval(*predictions)
        stack = np.stack([np.broadcast_to(np.asarray(head), signal.shape) for head in predictions])
        for column, start in enumerate(positions):
            region = slice(start + 16, start + 48)
            total[region] += weight[16:48]
            merged[:, region] += stack[:, column, 16:48] * weight[16:48]
    return merged[:, LENGTH:-LENGTH] / total[LENGTH:-LENGTH]


@dataclass(frozen=True, kw_only=True)
class DoubletResult:
    """Continuous event readout with one entry per original detection.

    Attributes
    ----------
    events : Events
        Updated locations and heights. Confidence remains the locator score.
    refined : ndarray of bool
        True for each member of an accepted pair.
    timing_radius : ndarray
        Timing half-widths in samples, NaN for skipped events.
    height_radius : array or quantity
        Height half-widths in input units, NaN for skipped events. Both
        intervals target simultaneous 90% coverage per selected synthetic pair.
    """

    events: Events
    refined: np.ndarray
    timing_radius: np.ndarray
    height_radius: object


@dataclass(kw_only=True)
class ScientificResult(WaveformResult):
    """Aligned neural estimates, learned response parameters and diagnostic heads."""

    @property
    def initial(self):
        """Waveform in signal units before the eight neural corrections."""
        return self._quantity(self.heads["initial"])

    @property
    def noise(self):
        """Input noise RMS before conditioning limits, in signal units."""
        return self._quantity(self.heads["noise"])

    @property
    def timing(self):
        """Learned center response at each sample, not a calibrated probability."""
        return self.heads["timing"]

    @cached_property
    def reconvolved(self):
        """Blended forward predictions using each patch's learned response."""
        return self._quantity(self.heads["reconstruction"])

    @property
    def estimated_kernel(self):
        """Representative dimensionless impulse response, centered at its middle index."""
        return self.kernel_at(sample=int(np.argmax(self.output)))

    def kernel_at(self, *, sample):
        """Estimate the local instrument response at one integer sample.

        Parameters
        ----------
        sample : int
            Zero-based index near a pulse center.

        Returns
        -------
        ndarray
            Peak-reference response on integer offsets spanning ±5 nominal
            widths. Its shape is constrained to an asymmetric Gaussian plus
            a damped causal oscillation.
        """
        if not isinstance(sample, (int, np.integer)) or not 0 <= sample < len(self.output):
            raise ValueError("Select an integer sample in the trace.")
        radius = int(np.ceil(5 * self.sigma))
        offset = np.arange(-radius, radius + 1)
        delta = offset / (self.local_width[sample] * (1 + self.heads["asymmetry"][sample] * (offset > 0)))
        tail = np.maximum(delta, 0)
        return np.exp(-0.5 * delta**2) + self.heads["ringing"][sample] * np.sin(3 * tail) * np.exp(-tail)

    @property
    def diagnostics(self):
        """Return normalized forward error, context length and correction count."""
        residual = self.trace.signal - self.heads["reconstruction"]
        return dict(model=self.model, sigma_samples=self.sigma, residual_rms=float(np.mean(residual**2) ** 0.5 / self.scale), edge_samples=int(np.ceil(3.2 * self.sigma)), iterations=ITERATIONS)

    def plot_inspection(self, *, start=0, stop=None, target=None, interactive=False, time_unit=None, signal_unit=None):
        """Inspect the measured signal, direct network samples and reconvolution.

        Parameters
        ----------
        start, stop : int, optional
            Half-open sample range for the initial view.
        target : array_like, optional
            Sharpened reference with matching signal units for physical data.
        time_unit, signal_unit : unit or str, optional
            Display units. Range endpoints and slider stay in sample indices.
        interactive : bool
            Add a sample range selector for interactive Matplotlib backends.

        Returns
        -------
        matplotlib.figure.Figure
            Linked axes. The timing score is a separate neural output.
        """
        from .joint_plots import inspection

        return inspection(result=self, start=start, stop=stop, target=target, interactive=interactive, time_unit=time_unit, signal_unit=signal_unit)

    def _check_doublet_model(self):
        """Guard the exact sampling and shape used by the projection layer."""
        if self.model != "scientific-gaussian" or not np.isclose(self.sigma, 5, rtol=0, atol=1e-8):
            raise ValueError("Doublet refinement needs response='gaussian' and a calibrated sigma of five samples.")

    def doublet_resolution(self, *, gaps=(4, 6, 8, 10, 12), trials=128, seed=73081, weak=False, backend="numpy"):
        """Estimate joint recovery versus spacing at this recording's noise level.

        Parameters
        ----------
        gaps : sequence of float
            Tested separations in samples from 3 to 13.
        trials : int
            Synthetic doublets per gap, each with a fresh random midpoint.
        seed : int
            Nonnegative simulation seed.
        weak : bool
            Set the second height to one quarter of the first. Otherwise
            sample both independently from 0.45 to 1.30 reference heights.
        backend : str
            Inference backend for simulated records, numpy or mlx.

        Returns
        -------
        pandas.DataFrame
            Joint success before and after refinement, Wilson 95% limits
            on refined success and fraction selected. Success requires
            exactly two detections within two samples and 10% in height.
            Assumes white Gaussian noise, known pedestal and sigma of five
            samples. No experimental labels enter this simulation.
        """
        import pandas as pd

        self._check_doublet_model()
        noise = self.heads["noise"] / self.scale
        gaps = np.asarray(gaps, dtype=float)
        if gaps.ndim != 1 or not gaps.size or not np.all((gaps >= 3) & (gaps <= 13)) or type(trials) is not int or trials < 1 or type(seed) is not int or seed < 0:
            raise ValueError("Provide gaps from 3 to 13 samples, positive trials and a nonnegative seed.")
        if not 0.009 <= noise <= 0.068:
            raise ValueError("Noise RMS must be 0.009 to 0.068 times the reference height.")
        rows = []
        for gap in np.unique(gaps):
            scores = pd.DataFrame(doublet_trials(noise=noise, gap=gap, weak=weak, count=trials, seed=seed, backend=backend))
            probability = scores.refined.mean()
            center = (trials * probability + 1.96**2 / 2) / (trials + 1.96**2)
            radius = 1.96 * np.sqrt(trials * probability * (1 - probability) + 1.96**2 / 4) / (trials + 1.96**2)
            rows.append(dict(gap_samples=gap, noise_ratio=noise, original=scores.original.mean(), refined=probability, lower=max(0, center - radius), upper=min(1, center + radius), selected=scores.selected.mean()))
        return pd.DataFrame(rows)

    def refine_doublets(self):
        """Refine isolated Gaussian pairs without altering the waveform or event count.

        Returns
        -------
        DoubletResult
            Events in acquisition order, selection mask and simultaneous
            error radii. Unselected events retain their original estimates.

        Notes
        -----
        Requires the Gaussian checkpoint, a known baseline and sigma of
        five samples. The model was trained on isolated positive doublets
        with additive white noise. Neither missed pulses nor false splits
        are covered by the synthetic interval calibration.
        """
        self._check_doublet_model()
        events = self.events
        times = events.positions.copy()
        heights = events.heights.copy()
        selected = np.zeros(len(events), dtype=bool)
        timing_radius = np.full(len(events), np.nan)
        height_radius = timing_radius.copy()
        ambiguous = events.ambiguous.copy()
        noise = self.heads["noise"] / self.scale
        # A third pulse within six sigma can contaminate the 43-sample window.
        gaps = np.diff(times)
        first = np.flatnonzero((gaps >= 2.5) & (gaps <= 13) & (np.r_[np.inf, gaps][:-1] >= 30) & (np.r_[gaps, np.inf][1:] >= 30))
        origins = np.rint((times[first] + times[first + 1]) / 2).astype(int)
        complete = (origins >= 21) & (origins + 21 < len(self.output))
        first, origins = first[complete], origins[complete]
        if len(first) and 0.009 <= noise <= 0.068:
            weights = _load(backend=np, name="doublet")
            windows = (self.trace.signal[origins[:, None] + GRID.astype(int)] - self.heads["pedestal"]) / self.scale
            offsets, levels, forward, errors = estimate(windows=windows, noise=np.full((len(first), 1), noise), weights=weights)
            proposed = origins[:, None] + offsets
            pairs = first[:, None] + np.arange(2)
            accepted = (np.max(abs(proposed - times[pairs]), axis=1) <= 2.5) & (levels.min(axis=1) > 0) & (levels.max(axis=1) < 1.5) & (np.mean((forward - windows) ** 2, axis=1) < (1.6 * noise) ** 2)
            indices = pairs[accepted]
            selected[indices] = True
            times[indices] = proposed[accepted]
            heights[indices] = levels[accepted] * self.scale
            timing_radius[indices] = errors[accepted, :2] * CALIBRATION
            height_radius[indices] = errors[accepted, 2:] * CALIBRATION * self.scale
            ambiguous[indices] |= (timing_radius[indices] > 2) | (height_radius[indices] > 0.1 * heights[indices])
        updated = replace(events, positions=times, amplitudes=heights, uncertainty=height_radius, ambiguous=ambiguous)
        return DoubletResult(events=updated, refined=selected, timing_radius=timing_radius, height_radius=self._quantity(height_radius))

    def detect(self, *, threshold=None, prominence=None, interpolate=True):
        """Read events from local maxima of the separate center response.

        Parameters
        ----------
        threshold : float or quantity, optional
            Minimum learned height in signal units. Defaults to 10% of scale.
        prominence : float, optional
            Dimensionless timing prominence, default 0.06.
        interpolate : bool
            Use parabolic sub-sample timing and interpolate height and width.

        Returns
        -------
        Events
            Filtered event estimates. Extraction leaves the waveform untouched.
        """
        unit = self.trace.metadata.get("signal_unit")
        minimum = 0.1 * self.scale if threshold is None else signal_magnitude(threshold, unit=unit, name="threshold")
        contrast = 0.06 if prominence is None else magnitude(prominence, unit=None)
        if min(minimum, contrast) < 0:
            raise ValueError("Nonnegative thresholds required.")
        _, positions, scores = _read_peaks(values=self.timing, height=0.28, prominence=contrast, interpolate=interpolate)
        grid = np.arange(len(self.output))
        heights = np.interp(positions, grid, self.heads["amplitude"])
        keep = heights >= minimum
        samples = positions[keep]
        return Events(
            positions=samples,
            amplitudes=heights[keep],
            widths=np.interp(samples, grid, self.local_width),
            confidence=np.clip(scores[keep], 0, 1),
            uncertainty=np.full(len(samples), np.nan),
            ambiguous=scores[keep] < 0.5,
            baseline=np.asarray(getattr(self.baseline, "magnitude", self.baseline)),
            trace=self.trace,
        )


@dataclass(frozen=True, kw_only=True)
class Scientific:
    """Offline FP32 neural reconstruction with eight learned correction steps.

    Parameters
    ----------
    amplitude, baseline, noise_std : scalar or quantity
        Reference pulse height, pedestal and optional white-noise RMS in
        trace units. By default estimate RMS from second differences.
    sigma : float, quantity or None
        Nominal Gaussian width in samples or time. Defaults to five samples.
        None estimates it from isolated pulses in the supplied trace.
    sampling_rate : float or quantity, optional
        Calibration sample rate in Hz.
    response : str
        Use "adaptive" for variable shapes or "gaussian" for a known fixed width.
    backend : str
        Portable NumPy CPU or optional MLX on Apple silicon.
    phases : int
        Number of shifted window grids to average, from one to sixteen.
    """

    amplitude: object = 1.0
    sigma: object = 5.0
    baseline: object = 0.0
    noise_std: object = None
    sampling_rate: object = None
    backend: str = "numpy"
    phases: int = 4
    response: str = "adaptive"

    @classmethod
    def from_instrument(cls, *, instrument, **options):
        """Use widths, baseline, reference amplitude and noise from separate controls."""
        if instrument.calibration is None:
            raise ValueError("Use a calibrated instrument.")
        return cls.from_calibration(calibration=instrument.calibration, **options)

    target_ratio = RATIO

    @property
    def name(self):
        """Return the identifier of the loaded checkpoint."""
        return "scientific-gaussian" if self.response == "gaussian" else "scientific"

    def __post_init__(self):
        if self.response not in ("adaptive", "gaussian"):
            raise ValueError("Choose adaptive or gaussian response.")
        if self.backend not in ("numpy", "mlx") or type(self.phases) is not int or not 1 <= self.phases <= 16:
            raise ValueError("Choose numpy or mlx and 1 to 16 phases.")

    @classmethod
    def from_calibration(cls, *, calibration, backend="numpy", phases=4, response="adaptive"):
        """Use independent controls to set reference scale, width, pedestal and noise."""
        reference = Waveform.from_calibration(calibration=calibration, use_noise=True)
        return cls(amplitude=reference.amplitude, sigma=reference.sigma, baseline=reference.baseline, noise_std=reference.noise_std, sampling_rate=reference.sampling_rate, backend=backend, phases=phases, response=response)

    def deconvolve(self, trace):
        """Infer sharpened voltage and local response on the original sample grid.

        Parameters
        ----------
        trace : Trace
            Finite, uniformly sampled positive-pulse recording.

        Returns
        -------
        ScientificResult
            Direct network samples with isolated height target and nominal
            width ratio 0.26. The target does not preserve integrated area.
        """
        unit = trace.metadata.get("signal_unit")
        scale = signal_magnitude(self.amplitude, unit=unit, name="amplitude")
        pedestal = signal_magnitude(self.baseline, unit=unit, name="baseline")
        if unit and self.sampling_rate is not None:
            validate_quantity(self.sampling_rate, unit="Hz", name="sampling_rate", registry=ureg, scalar=True, positive=True)
        if self.sampling_rate is not None and (trace.metadata.get("time_unit") != "s" or not np.isclose(trace.dx * magnitude(self.sampling_rate, unit="Hz"), 1)):
            raise ValueError("Trace and calibration sampling rates disagree.")
        if scale <= 0 or len(trace.signal) < 4 or not np.isfinite(trace.signal).all():
            raise ValueError("Provide positive reference height and at least four finite samples.")
        width = Calibration.from_trace(trace=trace).sigma if self.sigma is None else trace.samples(self.sigma)
        if not 3 <= width <= 40:
            raise ValueError("Scientific supports nominal sigma of 3 to 40 samples.")
        samples = np.arange(len(trace.signal))
        values = (trace.signal - pedestal) / scale
        rms = _noise_rms(values=values) if self.noise_std is None else signal_magnitude(self.noise_std, unit=unit, name="noise_std") / scale
        if rms < 0:
            raise ValueError("Use nonnegative noise RMS.")
        step = width / 5.0
        if step != 1:
            grid = np.arange(int(np.ceil(samples[-1] / step)) + 1) * step
            if step > 1:
                values = gaussian_filter1d(values, 0.5 * np.sqrt(step**2 - 1))
            values = CubicSpline(samples, values, bc_type="natural")(np.minimum(grid, samples[-1]))
        predictions = _predict(values=values, rms=np.clip(rms, 0.002, 0.075), backend=self.backend, phases=self.phases, name=self.name)
        if step != 1:
            predictions = CubicSpline(grid, predictions, axis=1, bc_type="natural")(samples)
        wave, height, timing, error, local_width, base, asym, ring, restored, initial, _ = predictions
        baseline = pedestal + base * scale
        heads = dict(
            pedestal=pedestal, initial=np.maximum(0, initial) * scale, amplitude=np.maximum(0, height) * scale, timing=timing, uncertainty=np.maximum(0, error) * scale, width_ratio=local_width / 5, noise=float(rms * scale), asymmetry=asym, ringing=ring, reconstruction=restored * scale + pedestal
        )
        return ScientificResult(trace=trace, output=np.maximum(0, wave) * scale, scale=scale, sigma=width, baseline=baseline * ureg.Unit(unit) if unit else baseline, model=self.name, target_ratio=RATIO, heads=heads)

    def detect(self, trace):
        """Extract events after floating-point waveform reconstruction."""
        from .core.types import Trace

        return self.deconvolve(trace if isinstance(trace, Trace) else Trace(signal=trace)).events


@dataclass(frozen=True, kw_only=True)
class Streaming(WaveformV3):
    """Fixed-rate model with V3 Precision and compressed V4 Standard or Nano profiles."""

    @property
    def name(self):
        """Expose the exact archive used for simulation and RTL export."""
        if self.profile not in ("nano", "standard", "precision"):
            raise ValueError("Unknown streaming profile.")
        return "v3-precision" if self.profile == "precision" else "v4-" + self.profile

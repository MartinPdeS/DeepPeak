"""Labelled acquisitions with physical sampling and independent group splits."""

from dataclasses import dataclass, field, replace
import numpy as np
from scipy.signal import butter, sosfilt
from .core.types import Trace
from .core.acquisition import magnitude
from .events import Events
from .kernels import Gaussian
from .arrivals import Poisson


@dataclass(frozen=True, kw_only=True)
class Population:
    """A named arrival process and its pulse shape."""

    name: str
    arrival: Poisson
    kernel: Gaussian


@dataclass(frozen=True, kw_only=True)
class Instrument:
    """Noise sources in application order, causal bandwidth and optional ADC."""

    noise: tuple = ()
    bandwidth: object = None
    bit_depth: int | None = None
    voltage_range: object = None

    calibration: object = None
    gain_jitter: float = 0.0
    sample_jitter: float = 0.0
    ringing: float = 0.0
    undershoot: float = 0.0
    missing_codes: tuple = ()

    @classmethod
    def calibrate(cls, *, signals, sampling_rate, **electronics):
        """Fit isolated control rows at the supplied rate in Hz."""
        from .waveforms import Calibration

        return cls(calibration=Calibration.from_pulses(signals=signals, sampling_rate=sampling_rate), **electronics)

    @classmethod
    def from_trace(cls, *, trace, **electronics):
        """Estimate pulse shape, noise and pedestal from separate isolated controls.

        Parameters
        ----------
        trace : Trace
            Uniform reference acquisition with a known sampling rate.
        **electronics : dict
            Known frontend settings. Timing jitter is in samples, gain jitter
            is fractional and ringing and undershoot are relative amplitudes.

        Returns
        -------
        Instrument
            Calibrated source for labelled synthetic windows.
        """
        from .waveforms import Calibration

        return cls(calibration=Calibration.from_trace(trace=trace), **electronics)

    def train(self, *, n_signals=1_000_000, seed=461391):
        """Train a local waveform network on this instrument's fixed empirical response.

        Parameters
        ----------
        n_signals : int
            Number of synthetic windows, at least 4096. Larger runs improve
            waveform accuracy. Training uses bounded batches on the CPU.
        seed : int
            Nonnegative random seed for initialization and synthetic data.

        Returns
        -------
        DeepPeak.models.InstrumentModel
            Frozen response, acquisition scales and neural coefficients.

        Notes
        -----
        Requires separate isolated controls with a stable response and
        width of 2 to 64 samples. Synthetic windows vary times, overlap,
        heights and baseline noise. Simulation-only electronics are not
        applied again to the measured response.
        """
        from .instrument_model import InstrumentModel

        if self.calibration is None:
            raise ValueError("Calibrate the instrument first.")
        return InstrumentModel._train(calibration=self.calibration, n_signals=n_signals, seed=seed)

    def plot(self):
        """Plot measured impulse response, width spread, pedestal and noise PSD."""
        if self.calibration is None:
            raise ValueError("Supply isolated controls first.")
        return self.calibration.plot()

    def simulate(self, *, n_signals, overlap_probability=0.8, seed=42, samples=128, shape="empirical", noise_model="measured", max_events=3, ratio=None, separation=None, width_factor=1.0, noise_factor=1.0, event_count=None):
        """Generate independent instrument windows and continuous arrival truth.

        Parameters
        ----------
        n_signals, samples : int
            Number of windows and samples per window.
        overlap_probability : float
            Probability of drawing a close pair when counts are random.
        seed : int
            Independent acquisition seed. Use different seeds across studies.
        shape, noise_model : str
            Empirical, Gaussian, Lorentzian, Voigt or asymmetric pulses and
            measured, white, pink, correlated, shot or impulsive noise.
        max_events, event_count : int
            Upper bound up to 30 and optional exact count per window.
        ratio, separation : float, optional
            Second/first height ratio and pair separation in samples.
        width_factor, noise_factor : float
            Multipliers on calibrated widths and RMS.

        Returns
        -------
        Dataset
            Observations, clean responses and event tables in storage units.
        """
        from scipy.special import voigt_profile

        c = self.calibration
        if c is None:
            raise ValueError("Calibrate the instrument before simulation.")
        if any(type(n) is not int or n < 1 for n in (n_signals, samples, max_events)) or samples < 16 or max_events > 30 or not 0 <= overlap_probability <= 1:
            raise ValueError("Expected positive counts, at least 16 samples, up to 30 events and probability in [0,1].")
        if event_count is not None and (type(event_count) is not int or not 0 <= event_count <= max_events):
            raise ValueError("Invalid event count.")
        if ratio is not None and not 0.01 <= ratio <= 1:
            raise ValueError("Use height ratios from 0.01 to 1.")
        if separation is not None and not 0 < separation < samples - 2:
            raise ValueError("Pair must fit the sample grid.")
        if not np.isfinite([width_factor, noise_factor, self.sample_jitter, self.gain_jitter, self.ringing, self.undershoot]).all() or width_factor <= 0 or min(noise_factor, self.sample_jitter, self.gain_jitter) < 0:
            raise ValueError("Invalid drift or jitter.")
        if shape not in ("empirical", "gaussian", "lorentzian", "voigt", "asymmetric") or noise_model not in ("measured", "white", "pink", "correlated", "shot", "impulsive"):
            raise ValueError("Unknown pulse or noise model.")
        rng = np.random.default_rng(seed)
        grid = np.arange(samples)
        size = (n_signals, samples)
        labels = np.zeros(size, np.uint8)
        clean = np.zeros(size)
        observed = np.empty(size)
        events = []
        frequencies = np.fft.rfftfreq(samples, 1 / c.sampling_rate)
        density = np.interp(frequencies, c.frequency, c.noise_psd)
        if noise_model == "pink":
            density = 1 / np.maximum(frequencies, frequencies[1])
        if noise_model == "correlated":
            density = 1 / (1.64 - 1.6 * np.cos(2 * np.pi * frequencies / c.sampling_rate))
        if noise_model in ("measured", "pink", "correlated"):
            density[0] = 0
            power = 2 * density.sum() - (density[-1] if samples % 2 == 0 else 0)
            gain = np.sqrt(samples * density / max(power, 1e-30))
        scale = np.percentile(c.heights, 90)
        for i in range(n_signals):
            pair = rng.random() < overlap_probability and max_events >= 2
            count = event_count if event_count is not None else (2 if pair else rng.integers(0, max_events + 1))
            positions = np.sort(rng.uniform(1, samples - 2, count))
            if count == 2 and (pair or separation is not None):
                gap = separation if separation is not None else min(samples - 3, rng.uniform(0.1, 2.5) * c.sigma)
                positions = (samples - 1) / 2 + rng.uniform(-0.45, 0.45) + np.array([-gap / 2, gap / 2])
            indices = rng.integers(len(c.widths), size=count)
            widths = c.widths[indices] * width_factor
            heights = c.heights[indices] * np.exp(rng.normal(0, self.gain_jitter, count))
            if ratio is not None and count == 2:
                heights[1] = heights[0] * ratio
            offset = (grid[:, None] + rng.normal(0, self.sample_jitter, (samples, 1)) - positions) / widths
            if shape == "empirical":
                response = np.interp(offset * c.sigma, np.arange(len(c.response)) - len(c.response) // 2, c.response, left=0, right=0)
            elif shape == "lorentzian":
                response = 1 / (1 + offset**2)
            elif shape == "voigt":
                response = voigt_profile(offset, 1, 0.5) / voigt_profile(0, 1, 0.5)
            else:
                if shape == "asymmetric":
                    offset = np.where(offset > 0, offset / 1.35, offset)
                response = np.exp(-0.5 * offset**2)
            tail = np.maximum(offset, 0)
            response += np.exp(-tail / 3) * (self.ringing * np.sin(4 * tail) - self.undershoot * tail)
            clean[i] = response @ heights
            np.add.at(labels[i], np.rint(positions).astype(int), 1)
            background = np.linspace(*rng.choice(c.background, 2), samples)
            noise = rng.normal(size=samples)
            if noise_model in ("measured", "pink", "correlated"):
                noise = np.fft.irfft(np.fft.rfft(noise) * gain, n=samples)
            elif noise_model == "shot":
                intensity = np.maximum(clean[i] / scale, 0) * 100
                noise = (rng.poisson(intensity) - intensity) / 10
            elif noise_model == "impulsive":
                noise *= np.where(rng.random(samples) < 0.01, 10, 1)
            observed[i] = self.acquire(clean=background + clean[i] + noise * c.noise_rms * noise_factor, rng=rng, rate=c.sampling_rate)
            missing = np.full(count, np.nan)
            events.append(Events(positions, heights, widths, missing, missing, np.zeros(count, bool), background))
        metadata = dict(calibration=c, seed=seed, shape=shape, noise_model=noise_model)
        if c.unit:
            metadata["signal_unit"] = c.unit
        return Dataset(signals=observed, clean_signals=clean, labels=labels, events=events, sampling_rate=c.sampling_rate, acquisition=[f"{seed}-{i}" for i in range(n_signals)], metadata=metadata)

    def acquire(self, *, clean, rng, rate):
        """Return observed voltages using a second-order lowpass and uniform ADC."""
        signal = clean.copy()
        for source in self.noise:
            signal = source.apply(rng=rng, signal=signal)
        if self.bandwidth is not None:
            signal = sosfilt(butter(2, magnitude(self.bandwidth, unit="Hz"), fs=rate, output="sos"), signal)
        if self.voltage_range is not None:
            low, high = [magnitude(value, unit="V") for value in self.voltage_range]
            if high <= low:
                raise ValueError("Expected increasing ADC bounds.")
            signal = np.clip(signal, low, high)
            if self.bit_depth is not None:
                if not isinstance(self.bit_depth, int) or not 1 <= self.bit_depth <= 32:
                    raise ValueError("ADC depth must be 1–32 bits.")
                step = (high - low) / (2**self.bit_depth - 1)
                codes = np.rint((signal - low) / step)
                for code in sorted(set(self.missing_codes)):
                    if type(code) is not int or not 0 <= code < 2**self.bit_depth - 1:
                        raise ValueError("Missing codes must have a higher valid code.")
                    codes[codes == code] += 1
                signal = low + codes * step
        elif self.bit_depth is not None:
            raise ValueError("Specify voltage_range for quantization.")
        return signal


@dataclass(kw_only=True, repr=False)
class Dataset:
    """Collection of equal-length traces and optional aligned waveform and event truth.

    Parameters
    ----------
    signals : ndarray
        Shape (recordings, samples), in the native storage unit.
    sampling_rate : float or quantity
        Samples per second.
    acquisition : sequence
        One source identifier per row. Windows from one recording must share an ID.
    """

    signals: np.ndarray
    sampling_rate: object
    acquisition: object
    labels: np.ndarray | None = None
    clean_signals: np.ndarray | None = None
    events: list | None = None
    metadata: dict = field(default_factory=dict)

    def __post_init__(self):
        self.signals = np.asarray(self.signals, dtype=float)
        self.sampling_rate = magnitude(self.sampling_rate, unit="Hz")
        self.acquisition = np.asarray(self.acquisition)
        if self.signals.ndim != 2 or min(self.signals.shape) < 1 or self.sampling_rate <= 0 or self.acquisition.shape != (len(self),):
            raise ValueError("Expected a nonempty trace matrix and one acquisition ID per row.")
        if self.events is not None and len(self.events) != len(self):
            raise ValueError("One event table per trace required.")
        for name in ("labels", "clean_signals"):
            value = getattr(self, name)
            if value is not None:
                if np.shape(value) != self.signals.shape:
                    raise ValueError("Labels and clean traces must align with signals.")
                setattr(self, name, np.asarray(value))

    def __len__(self):
        return len(self.signals)

    def __repr__(self):
        return f"Dataset(traces={len(self)}, samples={self.signals.shape[1]}, sampling_rate={self.sampling_rate:g} Hz)"

    def __getitem__(self, index):
        if isinstance(index, (int, np.integer)):
            return Trace(
                signal=self.signals[index],
                sampling_rate=self.sampling_rate,
                metadata={**self.metadata, "acquisition": self.acquisition[index].item()},
            )
        indices = np.arange(len(self))[index]
        return Dataset(
            signals=self.signals[indices],
            sampling_rate=self.sampling_rate,
            acquisition=self.acquisition[indices],
            labels=None if self.labels is None else self.labels[indices],
            clean_signals=None if self.clean_signals is None else self.clean_signals[indices],
            events=None if self.events is None else [self.events[i] for i in indices],
            metadata=self.metadata.copy(),
        )

    def split(self, *, fractions=(0.7, 0.15, 0.15), group_by="acquisition", seed=42):
        """Partition whole acquisition IDs into disjoint nonempty sets."""
        fractions = np.asarray(fractions, float)
        if group_by != "acquisition" or fractions.ndim != 1 or np.any(fractions <= 0) or not np.isclose(fractions.sum(), 1):
            raise ValueError("Choose positive acquisition fractions summing to one.")
        groups = np.random.default_rng(seed).permutation(np.unique(self.acquisition))
        if len(groups) < len(fractions):
            raise ValueError("Insufficient independent acquisitions for requested split.")
        cuts = np.rint(np.cumsum(fractions[:-1]) * len(groups)).astype(int)
        for i in range(len(cuts)):
            cuts[i] = np.clip(cuts[i], cuts[i - 1] + 1 if i else 1, len(groups) - len(cuts) + i)
        return tuple(self[np.isin(self.acquisition, part)] for part in np.split(groups, cuts))

    def detect(self, detector):
        """Return one event table per trace in input order."""
        return [detector.detect(trace) for trace in self]


class Simulator:
    """Simulate positive pulse events on a uniform grid in volts and seconds."""

    def __init__(self, *, sampling_rate, duration, seed=42):
        self.rate = magnitude(sampling_rate, unit="Hz")
        self.length = round(self.rate * magnitude(duration, unit="s"))
        if self.rate <= 0 or self.length < 2:
            raise ValueError("Require a positive rate and at least two samples.")
        self.seed = seed
        self.profile = None

    @classmethod
    def from_profile(cls, profile, *, sequence_length=1024, seed=42):
        """Reuse the empirical profile on its measured sampling grid."""
        simulator = cls(sampling_rate=profile.sampling_rate, duration=sequence_length / profile.sampling_rate, seed=seed)
        simulator.profile = profile
        return simulator

    def generate(self, *, n_traces, populations=(), instrument=None, seed=None):
        """Generate independent recordings. Pre-electronics truth retains coincident events."""
        seed = self.seed if seed is None else seed
        rng = np.random.default_rng(seed)
        groups = [f"{seed}:{row}" for row in range(n_traces)]
        if self.profile is not None:
            if populations or instrument is not None:
                raise ValueError("Choose a profile or explicit populations and instrument.")
            data = self.profile.generate(n_samples=n_traces, sequence_length=self.length, seed=seed)
            return Dataset(
                signals=data.signals,
                labels=data.labels,
                clean_signals=data.clean_signals,
                metadata=data.metadata,
                acquisition=groups,
                sampling_rate=self.rate,
            )
        if not populations or len({p.name for p in populations}) != len(populations):
            raise ValueError("Use one or more uniquely named populations.")
        clean = np.zeros((n_traces, self.length))
        labels = np.zeros_like(clean, dtype=int)
        events = []
        for row in range(n_traces):
            components = []
            for population in populations:
                times = population.arrival.sample(rng=rng, duration=(self.length - 1) / self.rate)
                parameters = []
                for value, unit in [(population.kernel.amplitude, "V"), (population.kernel.sigma, "s")]:
                    draws = value.sample(rng=rng, size=len(times), unit=unit) if hasattr(value, "sample") else np.full(len(times), magnitude(value, unit=unit))
                    if not np.all(np.isfinite(draws)) or np.any(draws <= 0):
                        raise ValueError("Positive finite heights and widths required.")
                    parameters.append(draws)
                for center, height, width in zip(times * self.rate, parameters[0], parameters[1] * self.rate):
                    kernel = population.kernel
                    extent = 7
                    if hasattr(kernel, "evaluate"):
                        extent = 64
                        if hasattr(kernel, "response"):
                            extent = len(kernel.response) / kernel.samples_per_sigma
                    left = max(0, int(center - extent * width))
                    right = min(self.length, int(center + extent * width) + 1)
                    offset = (np.arange(left, right) - center) / width
                    response = kernel.evaluate(offset=offset) if hasattr(kernel, "evaluate") else np.exp(-0.5 * offset**2)
                    clean[row, left:right] += height * response
                    labels[row, round(center)] += 1
                    components.append((center, height, width, population.name))
            components.sort()
            positions, heights, widths = np.asarray([item[:3] for item in components], dtype=float).reshape(-1, 3).T
            missing = np.full(len(positions), np.nan)
            events.append(
                Events(
                    positions,
                    heights,
                    widths,
                    missing,
                    missing,
                    np.zeros(len(positions), bool),
                    np.zeros(self.length),
                    metadata={"population": [item[3] for item in components]},
                )
            )
        signals = (instrument or Instrument()).acquire(clean=clean, rng=rng, rate=self.rate)
        events = [replace(event, trace=Trace(signal=signal, sampling_rate=self.rate, metadata={"signal_unit": "volt"})) for event, signal in zip(events, signals)]
        return Dataset(
            signals=signals,
            sampling_rate=self.rate,
            acquisition=groups,
            labels=labels,
            clean_signals=clean,
            events=events,
            metadata={"seed": seed, "signal_unit": "volt"},
        )


@dataclass(frozen=True, kw_only=True)
class ADC:
    """Uniform quantizer with bit depth and clipping bounds in volts."""

    bits: int
    voltage_range: tuple = (-1.0, 1.0)


@dataclass(frozen=True, kw_only=True)
class Simulation:
    """Single-population acquisition recipe in physical units.

    Parameters
    ----------
    sampling_rate, duration : scalar or quantity
        Samples per second and record length in seconds.
    pulse, events : object
        Pulse kernel and arrival process. Heights in volts and widths in seconds.
    noise : sequence
        Noise and electronics applied in order before quantization.
    adc : ADC, optional
        ADC bit depth and voltage limits.
    seed : int
        Seed used for independent acquisition IDs and reproducible draws.
    """

    sampling_rate: object
    duration: object
    pulse: object
    events: object
    noise: tuple = ()
    adc: ADC | None = None
    seed: int = 42

    def generate(self, *, size):
        """Return a Dataset of size independent recordings with individual event truth."""
        instrument = Instrument(noise=self.noise, bit_depth=self.adc.bits if self.adc else None, voltage_range=self.adc.voltage_range if self.adc else None)
        simulator = Simulator(sampling_rate=self.sampling_rate, duration=self.duration, seed=self.seed)
        population = Population(name="signal", arrival=self.events, kernel=self.pulse)
        return simulator.generate(n_traces=size, populations=[population], instrument=instrument)

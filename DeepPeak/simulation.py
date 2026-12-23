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
                signal = low + np.rint((signal - low) / step) * step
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

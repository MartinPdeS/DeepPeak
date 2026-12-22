"""Empirical pulse and noise characterization for uniformly sampled positive traces."""

from dataclasses import dataclass, asdict
from pathlib import Path
import json
import numpy as np
from scipy.signal import peak_widths, find_peaks, welch, fftconvolve
from DeepPeak.generation.dataset import DataSet


@dataclass(frozen=True)
class SignalProfile:
    """Empirical kernel, amplitudes, detected arrival rate and one-sided noise PSD."""

    sampling_rate: float
    kernel: np.ndarray
    amplitudes: np.ndarray
    rate: float
    baseline: float
    frequencies: np.ndarray
    density: np.ndarray
    acquisition: str

    isolated_fraction: float = 1.0
    widths: tuple = ()

    @property
    def noise(self):
        """Frequency and one-sided noise power density."""
        return self.frequencies, self.density

    amplitude_distribution = property(lambda self: self.amplitudes, doc="Empirical pulse heights.")
    width_distribution = property(lambda self: np.asarray(self.widths), doc="Isolated widths at half prominence in samples.")
    arrival_rate = property(lambda self: self.rate, doc="Detected rate per second.")

    def save(self, path):
        """Save the empirical profile to JSON."""
        Path(path).write_text(json.dumps(asdict(self), default=lambda value: value.tolist()))

    @classmethod
    def load(cls, path):
        """Read a saved JSON profile."""
        data = json.loads(Path(path).read_text())
        for key in ("kernel", "amplitudes", "frequencies", "density"):
            data[key] = np.asarray(data[key], float)
        return cls(**data)

    def plot(self):
        """Plot the median kernel, empirical amplitudes and background spectrum."""
        from matplotlib import pyplot as plt

        figure, axes = plt.subplots(1, 3, figsize=(10, 3), layout="constrained")
        axes[0].plot(np.arange(len(self.kernel)) - len(self.kernel) // 2, self.kernel)
        axes[0].set(xlabel="Sample offset", ylabel="Normalized height")
        axes[1].hist(self.amplitudes)
        axes[1].set(xlabel="Amplitude", ylabel="Count")
        axes[2].plot(self.frequencies, self.density)
        axes[2].set(xlabel="Frequency (Hz)", ylabel="Power density")
        return figure

    def generate(
        self,
        *,
        n_samples: int,
        sequence_length: int = 1024,
        seed: int,
        shot_gain: float | None = None,
        drift: float = 0.0,
        dead_time: int = 0,
        saturation: float | None = None,
        step: float | None = None,
    ):
        """Draw stationary Poisson arrivals on a discrete grid and colored Gaussian noise.

        Parameters
        ----------
        n_samples, sequence_length : int
            Number of traces and samples per trace.
        seed : int
            Independent simulation seed.
        shot_gain : float, optional
            Expected counts per positive signal unit.
        drift : float
            Sinusoid amplitude in trace units.
        dead_time : int
            Nonparalyzable holdoff in samples. Labels include lost arrivals.
        saturation, step : float, optional
            Upper clipping level and ADC increment in trace units.

        Returns
        -------
        DataSet
            Aligned input counts, clean post-holdoff pulses and noisy observations.
        """
        if min(n_samples, sequence_length) < 1 or dead_time < 0 or any(v is not None and (not np.isfinite(v) or v <= 0) for v in (shot_gain, saturation, step)) or not np.isfinite(drift):
            raise ValueError("Invalid acquisition settings.")
        rng = np.random.default_rng(seed)
        shape = (n_samples, sequence_length)
        labels = rng.poisson(self.rate / self.sampling_rate, shape)
        impulses = np.zeros(shape)
        for row in range(n_samples):
            available = 0
            for index in np.flatnonzero(labels[row]):
                if index >= available:
                    number = 1 if dead_time else labels[row, index]
                    impulses[row, index] = rng.choice(self.amplitudes, size=number).sum()
                    available = index + dead_time
        clean = fftconvolve(impulses, self.kernel[None, :], axes=1, mode="same")
        frequencies = np.fft.rfftfreq(sequence_length, 1 / self.sampling_rate)
        density = self.density.copy()
        density[1:-1] *= 0.5
        gain = np.sqrt(np.interp(frequencies, self.frequencies, density) * self.sampling_rate)
        noise = np.fft.irfft(np.fft.rfft(rng.normal(size=shape)) * gain, n=sequence_length)
        signal = clean.copy()
        if shot_gain is not None:
            signal += rng.poisson(np.maximum(clean, 0) * shot_gain) / shot_gain - np.maximum(clean, 0)
        signal += self.baseline + noise + drift * np.sin(2 * np.pi * np.arange(sequence_length) / sequence_length + rng.uniform(0, 2 * np.pi, (n_samples, 1)))
        if step is not None:
            signal = np.round(signal / step) * step
        if saturation is not None:
            signal = np.minimum(signal, saturation)
        return DataSet(
            signals=signal,
            clean_signals=clean,
            labels=labels,
            seed=seed,
            metadata={"acquisition": self.acquisition, "sampling_rate_hz": self.sampling_rate},
        )

    def generate_channels(
        self,
        *,
        gains,
        correlation: float,
        n_samples: int,
        sequence_length: int,
        seed: int,
        missing_fraction: float = 0.0,
    ):
        """Return aligned datasets with shared events and correlated background noise.

        Each channel scales the same pulse train by its gain. A common Gaussian
        component sets pairwise noise correlation between zero and one.
        Missing observations are NaN with a separate validity mask.
        """
        gains = np.asarray(gains, dtype=float)
        if gains.ndim != 1 or not gains.size or not np.isfinite(gains).all() or not 0 <= correlation <= 1 or not 0 <= missing_fraction <= 1:
            raise ValueError("Invalid channel configuration.")
        seeds = np.random.SeedSequence(seed).spawn(len(gains) + 2)
        rng = np.random.default_rng(seeds[0])
        base = self.generate(n_samples=n_samples, sequence_length=sequence_length, seed=int(seeds[1].generate_state(1)[0]))
        common = base.signals - base.clean_signals - self.baseline
        channels = []
        for gain, child in zip(gains, seeds[2:]):
            independent = self.generate(n_samples=n_samples, sequence_length=sequence_length, seed=int(child.generate_state(1)[0]))
            noise = independent.signals - independent.clean_signals - self.baseline
            clean = gain * base.clean_signals
            signal = clean + self.baseline + np.sqrt(correlation) * common + np.sqrt(1 - correlation) * noise
            valid = rng.random(signal.shape) >= missing_fraction
            channels.append(
                DataSet(
                    signals=np.where(valid, signal, np.nan),
                    valid=valid,
                    labels=base.labels.copy(),
                    clean_signals=clean,
                    seed=seed,
                    metadata={**base.metadata, "gain": gain},
                )
            )
        return channels


class SignalCharacterizer:
    """Estimate a profile from sparse, isolated, positive training pulses."""

    @staticmethod
    def from_trace(
        *,
        signal,
        sampling_rate: float,
        half_window: int = 32,
        prominence: float | None = None,
        acquisition: str = "unspecified",
    ) -> SignalProfile:
        """Estimate a median pulse and background spectrum.

        Parameters
        ----------
        signal : array_like
            One finite, real, uniformly sampled training recording.
        sampling_rate : float
            Samples per second.
        half_window : int
            Samples on each side of an isolated event.
        prominence : float, optional
            Minimum prominence in signal units. Defaults to eight robust noise scales.
        acquisition : str
            Identifier retained for split auditing.
        """
        signal = np.asarray(signal)
        if signal.ndim != 1 or not np.isrealobj(signal) or not np.isfinite(signal).all() or half_window < 2 or len(signal) < 2 * half_window + 1 or not np.isfinite(sampling_rate) or sampling_rate <= 0:
            raise ValueError("Expected finite trace, adequate window and positive sampling rate.")
        baseline = np.median(signal)
        centered = signal - baseline
        if prominence is None:
            prominence = 8 * 1.4826 * np.median(np.abs(centered))
        if not np.isfinite(prominence) or prominence < 0:
            raise ValueError("Invalid prominence.")
        peaks = find_peaks(centered, prominence=prominence, height=np.finfo(float).eps)[0]
        gaps = np.diff(np.r_[-half_window - 1, peaks, len(signal) + half_window])
        isolated = peaks[(gaps[:-1] > 2 * half_window) & (gaps[1:] > 2 * half_window)]
        if len(isolated) < 2:
            raise ValueError("Need at least two isolated positive pulses.")
        windows = centered[isolated[:, None] + np.arange(-half_window, half_window + 1)]
        kernel = np.median(windows / centered[isolated, None], axis=0)
        # Use only uninterrupted background blocks to avoid artificial spectral edges.
        size = min(256, 2 * half_window)
        mask = np.ones(len(signal), bool)
        for peak in peaks:
            mask[max(0, peak - half_window) : peak + half_window + 1] = False
        end = len(signal) // size * size
        blocks = centered[:end].reshape(-1, size)[mask[:end].reshape(-1, size).all(axis=1)]
        if not len(blocks):
            raise ValueError("Insufficient pulse-free background.")
        frequencies, power = welch(blocks, fs=sampling_rate, nperseg=size, detrend=False)
        return SignalProfile(
            sampling_rate,
            kernel,
            centered[isolated],
            len(peaks) * sampling_rate / len(signal),
            baseline,
            frequencies,
            power.mean(axis=0),
            acquisition,
            len(isolated) / len(peaks),
            tuple(peak_widths(centered, isolated)[0]),
        )

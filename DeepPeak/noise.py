"""Additive and signal-dependent noise for simulated voltages."""

from dataclasses import dataclass
import numpy as np
from .core.acquisition import magnitude


@dataclass(frozen=True, kw_only=True)
class Gaussian:
    """Additive independent Gaussian noise with standard deviation in volts."""

    std: object

    def apply(self, *, rng, signal):
        """Return noisy samples."""
        return signal + rng.normal(0, magnitude(self.std, unit="V"), signal.shape)


@dataclass(frozen=True, kw_only=True)
class Shot:
    """Poisson counts with gain in expected counts per volt."""

    gain: float

    def apply(self, *, rng, signal):
        """Resample the positive part of the waveform and retain negative values."""
        if not np.isfinite(self.gain) or self.gain <= 0:
            raise ValueError("Expected positive shot gain.")
        return np.minimum(signal, 0) + rng.poisson(np.maximum(signal, 0) * self.gain) / self.gain


@dataclass(frozen=True, kw_only=True)
class White(Gaussian):
    """Independent Gaussian noise with RMS in volts."""

    std: object = 0.001


@dataclass(frozen=True, kw_only=True)
class Pink:
    """Zero-mean 1/f noise with prescribed per-record RMS in volts."""

    std: object = 0.001

    def apply(self, *, rng, signal):
        """Shape a white spectrum in frequency space, independently by row."""
        scale = magnitude(self.std, unit="V")
        if scale < 0:
            raise ValueError("Noise scale must be nonnegative.")
        spectrum = np.fft.rfft(rng.normal(size=signal.shape))
        spectrum[..., 0] = 0
        spectrum[..., 1:] /= np.sqrt(np.arange(1, spectrum.shape[-1]))
        noise = np.fft.irfft(spectrum, n=signal.shape[-1])
        return signal + scale * noise / np.maximum(noise.std(axis=-1, keepdims=True), 1e-30)


@dataclass(frozen=True, kw_only=True)
class BaselineDrift:
    """Linear baseline change over one recording in volts."""

    change: object = 0.005

    def apply(self, *, rng, signal):
        """Add a ramp with zero initial offset."""
        return signal + magnitude(self.change, unit="V") * np.linspace(0, 1, signal.shape[-1])


@dataclass(frozen=True, kw_only=True)
class Ringing:
    """Causal damped electronic response in samples, with signed relative gain."""

    gain: float = -0.07
    period: float = 12.0
    decay: float = 20.0

    def apply(self, *, rng, signal):
        """Filter every row independently, with zero initial state."""
        from scipy.signal import lfilter

        if not np.all(np.isfinite([self.gain, self.period, self.decay])) or self.period <= 2 or self.decay <= 0:
            raise ValueError("Require finite gain, period > 2 and positive decay.")
        samples = np.arange(min(signal.shape[-1], int(8 * self.decay) + 1))
        taps = self.gain * np.exp(-samples / self.decay) * np.sin(2 * np.pi * samples / self.period)
        taps[0] = 1
        return lfilter(taps, [1.0], signal)

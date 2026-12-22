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

"""Distribution samplers retaining physical units until simulation."""

from dataclasses import dataclass
import numpy as np
from .core.acquisition import magnitude


@dataclass(frozen=True, kw_only=True)
class Uniform:
    """Uniform samples between two compatible scalar bounds."""

    minimum: object
    maximum: object

    def sample(self, *, rng, size, unit):
        """Draw values in the requested physical unit."""
        return rng.uniform(magnitude(self.minimum, unit=unit), magnitude(self.maximum, unit=unit), size)


@dataclass(frozen=True, kw_only=True)
class LogNormal:
    """Lognormal samples with dimensional median and logarithmic standard deviation."""

    median: object
    log_sigma: float

    def sample(self, *, rng, size, unit):
        """Draw values in the requested physical unit."""
        median = magnitude(self.median, unit=unit)
        if median <= 0 or not np.isfinite(self.log_sigma) or self.log_sigma < 0:
            raise ValueError("Invalid lognormal parameters.")
        return median * rng.lognormal(0, self.log_sigma, size)

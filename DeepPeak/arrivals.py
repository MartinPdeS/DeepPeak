"""Arrival processes for synthetic recordings."""

from dataclasses import dataclass
from .core.acquisition import magnitude


@dataclass(frozen=True, kw_only=True)
class Poisson:
    """Homogeneous Poisson arrivals at rate events per second."""

    rate: object

    def sample(self, *, rng, duration):
        """Return arrival times in seconds within a recording."""
        return rng.uniform(0, duration, rng.poisson(duration * magnitude(self.rate, unit="Hz")))

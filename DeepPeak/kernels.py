"""Pulse definitions shared between simulation and estimation."""

from dataclasses import dataclass


@dataclass(frozen=True, kw_only=True)
class Gaussian:
    """Gaussian standard deviation in samples or time and peak height in signal units.

    Simulation accepts distributions for either parameter. Fitting requires fixed sigma.
    """

    sigma: object
    amplitude: object = 1.0

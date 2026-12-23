"""Pulse definitions shared between simulation and estimation."""

from dataclasses import dataclass
from functools import cached_property
import numpy as np


@dataclass(frozen=True, kw_only=True)
class Gaussian:
    """Gaussian standard deviation in samples or time and peak height in signal units.

    Simulation accepts distributions for either parameter. Fitting uses a numeric reference sigma.
    """

    sigma: object
    amplitude: object = 1.0

    @classmethod
    def from_isolated(cls, *, signals, amplitude=1.0):
        """Estimate a reference width from independent isolated positive pulses.

        Parameters
        ----------
        signals : array_like
            Finite real array (pulses, samples) with one complete pulse and
            baseline on each side per row. Use the same sampling rate for
            calibration and analysis. Each row is normalized independently.
        amplitude : float or quantity
            Reference height in the target trace units, retained unchanged.

        Returns
        -------
        DeepPeak.kernels.Gaussian
            Median fitted standard deviation in samples. Calibration requires
            at least three acceptable fits. The input must be independently
            selected, since an unresolved blend can resemble a single pulse.
        """
        from .detection.width import fit_gaussians

        values = np.asarray(getattr(signals, "magnitude", signals))
        if values.ndim != 2 or values.shape[0] < 3 or values.shape[1] < 12 or not np.isrealobj(values) or not np.isfinite(values).all():
            raise ValueError("Provide at least three finite, real, isolated pulses as rows of at least 12 samples.")
        samples = np.arange(values.shape[1])
        accepted = []
        for row in values.astype(float, copy=False):
            background = np.percentile(row, 10)
            peak = np.argmax(row)
            height = row[peak] - background
            if height <= 0 or peak == 0 or peak == len(row) - 1:
                continue
            observed = (row - background) / height
            initial = max(1.0, np.count_nonzero(observed >= 0.5) / 2.355)
            result = fit_gaussians(samples=samples, observed=observed, centers=np.array([peak]), sigma=min(initial, len(row) / 4), bounds=(0.5, len(row) / 3))
            center, scale, width, _ = result.x
            rms = np.sqrt(2 * result.cost / len(row))
            if result.success and not result.active_mask.any() and min(center, len(row) - 1 - center) >= 3 * width and rms <= 0.12 * scale:
                accepted.append(width)
        if len(accepted) < 3 or len(accepted) * 2 <= len(values):
            raise ValueError("Need at least three well-fitted isolated pulses and a majority of usable rows.")
        return cls(sigma=float(np.median(accepted)), amplitude=amplitude)


@dataclass(frozen=True, kw_only=True)
class Lorentzian:
    """Simulation pulse with half-maximum half-width sigma in seconds."""

    sigma: object
    amplitude: object = 1.0

    def evaluate(self, *, offset):
        """Return relative height at normalized offsets."""
        return 1 / (1 + offset**2)


@dataclass(frozen=True, kw_only=True)
class Asymmetric:
    """Split Gaussian with trailing width equal to sigma times ratio."""

    sigma: object
    amplitude: object = 1.0
    ratio: float = 1.5

    def evaluate(self, *, offset):
        """Return a continuous unit-height pulse."""
        if not np.isfinite(self.ratio) or self.ratio <= 0:
            raise ValueError("Expected positive width ratio.")
        return np.exp(-0.5 * (offset / np.where(offset > 0, self.ratio, 1.0)) ** 2)


@dataclass(frozen=True, kw_only=True)
class ExGaussian:
    """Gaussian convolved with an exponential of time constant sigma times tail."""

    sigma: object
    amplitude: object = 1.0
    tail: float = 1.5

    @cached_property
    def _mode(self):
        from scipy.optimize import minimize_scalar
        from scipy.stats import exponnorm

        if not np.isfinite(self.tail) or self.tail <= 0:
            raise ValueError("Expected positive exponential decay.")
        return minimize_scalar(lambda x: -exponnorm.pdf(x, self.tail), bounds=(0, 10), method="bounded").x

    def evaluate(self, *, offset):
        """Align peak time to the mode of the exponentially modified Gaussian."""
        from scipy.stats import exponnorm

        return exponnorm.pdf(offset + self._mode, self.tail) / exponnorm.pdf(self._mode, self.tail)


@dataclass(frozen=True, kw_only=True)
class Measured:
    """Empirical shape with peak-centered offsets in units of sigma."""

    sigma: object
    response: object
    samples_per_sigma: float
    amplitude: object = 1.0

    def evaluate(self, *, offset):
        """Interpolate the normalized isolated response on a new sampling grid."""
        values = np.asarray(self.response, float)
        if values.ndim != 1 or len(values) < 3 or not np.isfinite(values).all() or values.max() <= 0 or not np.isfinite(self.samples_per_sigma) or self.samples_per_sigma <= 0:
            raise ValueError("Use a finite positive reference with a measured width.")
        return np.interp(offset * self.samples_per_sigma, np.arange(len(values)) - values.argmax(), values / values.max(), left=0, right=0)

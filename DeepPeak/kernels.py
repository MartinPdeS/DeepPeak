"""Pulse definitions shared between simulation and estimation."""

from dataclasses import dataclass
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

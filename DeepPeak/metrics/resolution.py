"""Local identifiability of sampled Gaussian doublets in white noise."""

import numpy as np


def gaussian_bounds(*, samples, centers, heights, sigma, noise_std, fit_width=False, fit_baseline=False):
    """Compute local Cramér–Rao standard deviation bounds for two pulses.

    Parameters
    ----------
    samples : array_like
        Distinct sample coordinates of shape (n,).
    centers, heights : array_like
        Two ordered center coordinates and two positive peak amplitudes.
    sigma : float
        Common Gaussian standard deviation in coordinate units.
    noise_std : float
        Known independent additive Gaussian noise RMS in amplitude units.
    fit_width, fit_baseline : bool
        Include an unknown shared width or constant background as nuisance
        parameters. Otherwise both are assumed known.

    Returns
    -------
    dict
        Jacobian of the noiseless signal, Fisher information, covariance
        bound and standard deviation bounds. Parameter order is centers,
        heights, then any fitted width and baseline. The dimensionless
        condition number uses width and maximum height as parameter scales.
        Bounds apply to locally unbiased estimators with known event count.
        They are not success rates or hard limits on biased estimators.

    Raises
    ------
    ValueError
        For invalid data or numerically unidentifiable parameters.
    """
    x, centers, heights = (np.asarray(value, dtype=float) for value in (samples, centers, heights))
    if x.ndim != 1 or centers.shape != (2,) or heights.shape != (2,) or not np.isfinite(np.r_[x, centers, heights, sigma, noise_std]).all():
        raise ValueError("Provide finite sample coordinates and two centers and heights.")
    if sigma <= 0 or noise_std <= 0 or min(heights) <= 0 or centers[0] >= centers[1] or len(np.unique(x)) != len(x):
        raise ValueError("Use distinct samples, ordered centers and positive scales.")
    distance = (x[:, None] - centers) / sigma
    basis = np.exp(-0.5 * distance**2)
    derivative = heights * distance * basis / sigma
    columns = [derivative, basis]
    scales = [sigma, sigma, max(heights), max(heights)]
    if fit_width:
        columns.append((derivative * distance).sum(axis=1))
        scales.append(sigma)
    if fit_baseline:
        columns.append(np.ones_like(x))
        scales.append(max(heights))
    jacobian = np.column_stack(columns)
    scaled = jacobian * scales / noise_std
    _, singular, right = np.linalg.svd(scaled, full_matrices=False)
    if len(singular) < len(scales) or singular[-1] <= np.finfo(float).eps * max(scaled.shape) * singular[0]:
        raise ValueError("Parameters are not identifiable at this sampling and precision.")
    factor = np.asarray(scales)[:, None] * right.T / singular
    covariance = factor @ factor.T
    return dict(jacobian=jacobian, information=jacobian.T @ jacobian / noise_std**2, covariance=covariance, std=np.sqrt(np.diag(covariance)), condition=singular[0] / singular[-1])

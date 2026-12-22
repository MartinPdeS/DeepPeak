"""Local width estimation for positive Gaussian pulses."""

import numpy as np
from scipy.optimize import least_squares, nnls
from ..events import Events, HybridDetector


def fit_gaussians(*, samples, observed, centers, sigma, bounds):
    """Fit positive heights, centers, one shared sigma and a constant baseline.

    Parameters
    ----------
    samples, observed : ndarray
        Equal length vectors of sample indices and scaled observations.
    centers : ndarray
        Initial locations in samples.
    sigma : float
        Initial shared standard deviation in samples.
    bounds : tuple of float
        Minimum and maximum standard deviations in samples.

    Returns
    -------
    scipy.optimize.OptimizeResult
        Centers followed by heights, common sigma and background.
    """
    count = len(centers)
    background = np.percentile(observed, 10)
    distance = samples[:, None] - centers
    heights = nnls(np.exp(-0.5 * (distance / sigma) ** 2), observed - background)[0]
    initial = np.r_[centers, heights, sigma, background]
    lower = np.r_[np.full(count, samples[0]), np.zeros(count), bounds[0], -np.inf]
    upper = np.r_[np.full(count, samples[-1]), np.full(count, np.inf), bounds[1], np.inf]

    def residual(parameters):
        """Return signed waveform residuals for the local observations."""
        offset = samples[:, None] - parameters[:count]
        return np.exp(-0.5 * (offset / parameters[-2]) ** 2) @ parameters[count : 2 * count] + parameters[-1] - observed

    def jacobian(parameters):
        """Differentiate the same waveform with respect to the fitted parameters."""
        width = parameters[-2]
        offsets = (samples[:, None] - parameters[:count]) / width
        basis = np.exp(-0.5 * offsets**2)
        center_gradient = offsets * basis * parameters[count : 2 * count] / width
        return np.column_stack((center_gradient, basis, (center_gradient * offsets).sum(axis=1), np.ones(len(samples))))

    return least_squares(residual, initial, jac=jacobian, bounds=(lower, upper), max_nfev=100)


def adaptive_events(*, signal, centers, scores, sigma):
    """Compare local counts at a common fitted width on scaled samples.

    Parameters
    ----------
    signal : ndarray
        One-dimensional normalized trace.
    centers, scores : ndarray
        Ordered neural proposals in samples and their raw scores.
    sigma : float
        Nominal Gaussian standard deviation in samples.

    Returns
    -------
    Events
        Local estimates with ambiguous model choices flagged. The Gaussian
        width is shared within a group, but can change between groups.
    """
    baseline = np.full_like(signal, np.median(signal))
    results = []
    boundaries = np.flatnonzero(np.diff(centers) > 10 * sigma) + 1
    for group in np.split(np.arange(len(centers)), boundaries):
        if not len(group):
            continue
        initial = centers[group]
        left = max(0, int(initial[0] - 5 * sigma))
        right = min(len(signal), int(initial[-1] + 5 * sigma) + 1)
        samples = np.arange(left, right)
        observed = signal[left:right]
        # Bound model search in crowded or truncated windows.
        if len(group) > 4 or len(samples) <= 2 * max(2, len(group)) + 2:
            fixed = HybridDetector(locator=None, sigma=sigma, radius=0.5 * sigma).refine(signal=observed, positions=initial - left, scores=scores[group])
            baseline[left:right] = fixed.baseline
            results.extend(zip(fixed.positions + left, fixed.heights, fixed.widths, fixed.scores, np.full(len(group), np.nan), np.ones(len(group), bool)))
            continue
        guesses = [np.array([np.average(initial, weights=scores[group])])]
        if len(group) == 1:
            guesses.append(np.clip(initial + np.array([-0.8, 0.8]) * sigma, samples[0], samples[-1]))
        else:
            # Merge the closest neighboring proposals first, keeping their order.
            reduced = initial.copy()
            while len(reduced) > 1:
                guesses.append(reduced)
                index = np.argmin(np.diff(reduced))
                reduced = np.r_[reduced[:index], reduced[index : index + 2].mean(), reduced[index + 2 :]]
        candidates = []
        n = len(samples)
        for guess in guesses:
            fit = fit_gaussians(samples=samples, observed=observed, centers=guess, sigma=sigma, bounds=(0.5 * sigma, 1.5 * sigma))
            if not fit.success:
                continue
            # All candidates use exactly the same observations and noise model.
            mse = max(2 * fit.cost / n, np.finfo(float).eps ** 2)
            bic = n * np.log(mse) + len(fit.x) * np.log(n)
            candidates.append((bic, len(guess), fit))
        if not candidates:
            results.extend((center, max(0.0, signal[round(center)] - baseline[left]), sigma, score, np.nan, True) for center, score in zip(initial, scores[group]))
            continue
        candidates.sort(key=lambda candidate: candidate[1])
        best = min(row[0] for row in candidates)
        # Prefer the smallest count within six BIC points of the minimum.
        _, count, fit = next(row for row in candidates if row[0] <= best + 6)
        ambiguous = len(candidates) != len(guesses) or any(other != count and value <= best + 6 for value, other, _ in candidates)
        ambiguous |= np.any(fit.active_mask) or np.linalg.cond(fit.jac) > 1e5
        baseline[left:right] = fit.x[-1]
        errors = np.full(count, np.nan)
        if not ambiguous:
            covariance = np.linalg.pinv(fit.jac.T @ fit.jac) * 2 * fit.cost / (n - len(fit.x))
            errors = np.sqrt(np.maximum(0, np.diag(covariance)[count : 2 * count]))
        order = np.argsort(fit.x[:count])
        # Changed counts have no one-to-one mapping to neural scores.
        confidences = scores[group] if count == len(group) else np.full(count, np.nan)
        for rank, index in enumerate(order):
            results.append((fit.x[index], fit.x[count + index], fit.x[-2], confidences[rank], errors[index], ambiguous))
    positions, heights, widths, confidence, uncertainty, flags = np.asarray(results, dtype=float).reshape(-1, 6).T
    return Events(positions, heights, widths, confidence, uncertainty, flags.astype(bool), baseline, metadata={"width_mode": "adaptive", "proposal_count": len(centers)})

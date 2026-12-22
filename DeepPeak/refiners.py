"""Estimation strategies for detected candidate sets."""

from dataclasses import dataclass, replace
import numpy as np
from scipy.optimize import least_squares
from .events import Events, HybridDetector
from .kernels import Gaussian


@dataclass(kw_only=True)
class LeastSquares:
    """Fit local mixtures against a constant background.

    Positions may move at most radius samples. Free sigma is bounded to
    half through twice the supplied value. Fitted errors are conditional
    on the event count, pulse family and independent noise assumption.
    """

    kernel: object
    optimize_position: bool = True
    optimize_width: bool = False
    positive_amplitudes: bool = True
    radius: float = 2.0

    def refine(self, *, trace, candidates):
        """Return fitted events with the same candidate count and original trace."""
        if not np.isfinite(self.radius) or self.radius <= 0:
            raise ValueError("A positive radius is required.")
        empirical = not isinstance(self.kernel, Gaussian)
        sigma = trace.samples(self.kernel.sigma) if not empirical else max(1, len(self.kernel) / 10)
        if sigma <= 0:
            raise ValueError("Expected a positive sigma.")
        if self.optimize_position and not self.optimize_width and self.positive_amplitudes:
            fitter = HybridDetector(locator=None, sigma=sigma, radius=self.radius, kernel=self.kernel if empirical else None)
            fitted = fitter.refine(signal=trace.signal, positions=candidates.positions, scores=candidates.scores)
            return replace(fitted, trace=trace)
        if empirical:
            raise ValueError("Sampled kernels require fixed shape and positive amplitudes with position refinement.")
        centers = candidates.positions.astype(float, copy=True)
        heights = np.zeros_like(centers)
        widths = np.full_like(centers, sigma)
        errors = np.full_like(centers, np.nan)
        ambiguous = np.zeros(len(centers), bool)
        baseline = np.full_like(trace.signal, np.median(trace.signal))
        scores = candidates.scores.copy()
        for group in np.split(np.arange(len(centers)), np.flatnonzero(np.diff(centers) > 12 * sigma) + 1):
            count = len(group)
            if not count:
                continue
            if count > 64:
                raise ValueError("A blend exceeds the local solver limit of 64 components.")
            initial = centers[group]
            left = max(0, int(initial[0] - 6 * sigma))
            right = min(trace.n_samples, int(initial[-1] + 6 * sigma) + 1)
            samples = np.arange(left, right)[:, None]
            observed = trace.signal[left:right]
            guess = np.r_[np.maximum(0, trace.signal[np.rint(initial).astype(int)] - baseline[left]), baseline[left]]
            lower = np.r_[np.full(count, 0 if self.positive_amplitudes else -np.inf), -np.inf]
            upper = np.full(count + 1, np.inf)
            if self.optimize_position:
                guess = np.r_[guess, initial]
                lower = np.r_[lower, np.maximum(0, initial - self.radius)]
                upper = np.r_[upper, np.minimum(trace.n_samples - 1, initial + self.radius)]
            if self.optimize_width:
                guess = np.r_[guess, widths[group]]
                lower = np.r_[lower, widths[group] * 0.5]
                upper = np.r_[upper, widths[group] * 2]

            def residual(parameters):
                """Evaluate a local mixture in sample coordinates."""
                locations = parameters[count + 1 : 2 * count + 1] if self.optimize_position else initial
                scales = parameters[-count:] if self.optimize_width else sigma
                return np.exp(-0.5 * ((samples - locations) / scales) ** 2) @ parameters[:count] + parameters[count] - observed

            fit = least_squares(residual, guess, bounds=(lower, upper), x_scale="jac")
            if self.optimize_position:
                centers[group] = fit.x[count + 1 : 2 * count + 1]
            if self.optimize_width:
                widths[group] = fit.x[-count:]
            baseline[left:right] = fit.x[count]
            heights[group] = fit.x[:count]
            freedom = len(observed) - len(guess)
            ambiguous[group] = not fit.success or freedom <= 0 or np.linalg.cond(fit.jac) > 1e5 or np.any(fit.active_mask)
            if not ambiguous[group].any():
                covariance = np.linalg.pinv(fit.jac.T @ fit.jac) * 2 * fit.cost / freedom
                errors[group] = np.sqrt(np.maximum(0, np.diag(covariance)[:count]))
        order = np.argsort(centers)
        return Events(centers, heights, widths, scores, errors, ambiguous, baseline, trace=trace)[order]

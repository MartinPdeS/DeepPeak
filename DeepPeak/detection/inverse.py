"""Experimental, windowed neural deconvolution of positive pulses."""

from dataclasses import replace
from pathlib import Path
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import least_squares
from scipy.signal import find_peaks
from scipy.special import expit
from ..core.acquisition import magnitude
from ..events import Detector, Events, HybridDetector
from ..kernels import Gaussian
from .width import adaptive_events


def _convolve(*, values, layer, activate=True):
    """Apply a zero-padded same-length temporal convolution."""
    weights, bias = layer
    radius = len(weights) // 2
    padded = np.pad(values, ((0, 0), (radius, radius), (0, 0)))
    windows = np.lib.stride_tricks.sliding_window_view(padded, len(weights), axis=1)
    features = np.ascontiguousarray(windows.swapaxes(-1, -2)).reshape(*values.shape[:2], -1)
    result = features @ weights.reshape(-1, len(bias)) + bias
    return result * expit(result) if activate else result


class NeuralDeconvolution(Detector):
    """Recover a sparse set of positive pulses with a pretrained neural network.

    Parameters
    ----------
    model : {"unrolled", "unet", "set"}
        Learned residual iterations, multiscale convolutions or ordered event slots.
    kernel : DeepPeak.kernels.Gaussian, optional
        Nominal pulse sigma in samples or time and reference height in trace
        units. Inputs are scaled to five samples per sigma and unit height.
    threshold : float, optional
        Minimum proposal score. Defaults to a validation-selected cutoff for
        each network. Scores are not calibrated probabilities.
    refine : bool
        Jointly refit proposed centers and heights with fixed Gaussian width.
        Isolated close pairs are marked ambiguous if one variable-width
        Gaussian has an equal or lower Bayesian information criterion.
        False returns neural estimates directly, without ambiguity checks.
    width_mode : {"fixed", "adaptive"}
        Adaptive refinement compares event counts while estimating a shared
        width per isolated group, bounded to 0.5–1.5 times the nominal sigma.
        Requires refinement. Changed counts have undefined neural scores.
    path : path-like, optional
        Custom numeric archive produced by the training workflow.

    Notes
    -----
    Input traces should have a near-zero baseline. The network sees windows
    of 64 normalized samples and blends predictions in overlapping regions.
    Near boundaries and under shape mismatch, validate on reference signals.
    """

    def __init__(self, *, model="unrolled", kernel=Gaussian(sigma=5.0), threshold=None, refine=True, path=None, width_mode="fixed"):
        if width_mode not in ("fixed", "adaptive") or (width_mode == "adaptive" and not refine):
            raise ValueError("Choose fixed or adaptive width_mode. Adaptive width requires refinement.")
        self.width_mode = width_mode
        if model not in ("unrolled", "unet", "set"):
            raise ValueError("Choose unrolled, unet or set.")
        if not isinstance(kernel, Gaussian):
            raise TypeError("Expected a Gaussian reference kernel.")
        self.architecture = model
        self.kernel = kernel
        self.refine = refine
        self.path = Path(path) if path is not None else Path(__file__).parents[1] / "weights" / f"inverse-{model}.npz"
        with np.load(self.path, allow_pickle=False) as archive:
            if str(archive["architecture"]) != model:
                raise ValueError("Model and archive disagree.")
            cutoff = float(archive["threshold"]) if threshold is None else float(threshold)
            if not 0 < cutoff < 1:
                raise ValueError("Expected a threshold strictly between zero and one.")
            super().__init__(threshold=cutoff)
            self.layers = [(archive[f"w{i}"], archive[f"b{i}"]) for i in range({"unrolled": 9, "unet": 6, "set": 4}[model])]
            if model == "unrolled":
                self.instrument = archive["instrument"]

    @property
    def config(self):
        """Return the settings required to reload this detector."""
        return dict(
            model=self.architecture,
            kernel=self.kernel,
            threshold=self.threshold,
            refine=self.refine,
            width_mode=self.width_mode,
            path=str(self.path),
        )

    def predict_windows(self, *, signals):
        """Return raw location and parameter channels on normalized input windows.

        Parameters
        ----------
        signals : array_like
            Finite real values of shape (batch, 64) at five samples per sigma.

        Returns
        -------
        ndarray
            Shape (batch, 64, 4) or (batch, 20, 4) for ordered slots.
            Channels are logit, location, height and width before decoding.
        """
        values = np.asarray(signals)
        if values.ndim != 2 or values.shape[1] != 64 or not len(values) or not np.isrealobj(values) or not np.isfinite(values).all():
            raise ValueError("Expected finite real windows of shape (batch, 64).")
        values = values.astype(np.float32, copy=False)
        if self.architecture == "set":
            for weights, bias in self.layers[:-1]:
                values = values @ weights + bias
                values *= expit(values)
            weights, bias = self.layers[-1]
            return (values @ weights + bias).reshape(-1, 20, 4)
        if self.architecture == "unrolled":
            states = [values]
            residual = values
            impulses = np.zeros_like(values)
            for weights, bias in self.layers[:5]:
                impulses = np.maximum(0, impulses + (residual @ weights + bias))
                residual = values - impulses @ self.instrument
                states.append(impulses)
            hidden = np.stack([*states, residual], axis=-1)
            for layer in self.layers[5:-1]:
                hidden = _convolve(values=hidden, layer=layer)
        else:
            hidden = values[..., None]
            skips = []
            for layer in self.layers[:2]:
                hidden = _convolve(values=hidden, layer=layer)
                skips.append(hidden)
                hidden = (hidden[:, ::2] + hidden[:, 1::2]) * 0.5
            hidden = _convolve(values=hidden, layer=self.layers[2])
            for layer, skip in zip(self.layers[3:5], reversed(skips)):
                hidden = _convolve(values=np.concatenate([skip, np.repeat(hidden, 2, axis=1)], axis=-1), layer=layer)
        return _convolve(values=hidden, layer=self.layers[-1], activate=False)

    def proposals(self, *, trace):
        """Return ordered candidate rows with position, score, height and sigma in native units."""
        sigma = trace.samples(self.kernel.sigma)
        scale = magnitude(self.kernel.amplitude, unit=trace.metadata.get("signal_unit"))
        if not 2 <= sigma <= 20 or scale <= 0:
            raise ValueError("Choose sigma from 2 to 20 samples and a positive reference height.")
        step = sigma / 5.0
        signal = trace.signal / scale
        if step > 1:
            signal = gaussian_filter1d(signal, 0.45 * np.sqrt(step**2 - 1))
        grid = np.arange(0, len(signal), step)
        samples = np.interp(grid, np.arange(len(signal)), signal)
        padded = np.pad(samples, (32, 64))
        windows = np.lib.stride_tricks.sliding_window_view(padded, 64)[::32]
        raw = np.concatenate([self.predict_windows(signals=windows[start : start + 256]) for start in range(0, len(windows), 256)])
        if self.architecture == "set":
            logits, shift, amplitude, width = raw.transpose(2, 0, 1)
            local = 63 * expit(shift)
            positions = (local + np.arange(len(windows))[:, None] * 32 - 32) * step
            # A narrow overlap admits slots that straddle the midpoint.
            keep = (local >= 14) & (local < 50) & (positions >= 0) & (positions <= len(signal) - 1)
            values = np.column_stack([positions[keep], expit(logits[keep]), np.logaddexp(0, amplitude[keep]) * scale, (1 + 0.4 * np.tanh(width[keep])) * sigma])
            owners = np.nonzero(keep)[0]
            accepted = np.ones(len(values), bool)
            boundaries = np.searchsorted(owners, np.arange(len(windows) + 1))
            for owner in range(len(windows) - 1):
                previous = np.arange(boundaries[owner], boundaries[owner + 1])
                following = np.arange(boundaries[owner + 1], boundaries[owner + 2])
                if previous.size and following.size:
                    distances = abs(values[previous, 0, None] - values[following, 0])
                    for left, right in zip(*np.nonzero(distances < 2 * step)):
                        first, second = previous[left], following[right]
                        accepted[first if values[first, 1] < values[second, 1] else second] = False
            return values[accepted][np.argsort(values[accepted, 0])]
        # Blend logits before extracting peaks. Separate sub-sample decisions
        # can otherwise drop or duplicate an event exactly on a window seam.
        blend = np.clip((np.arange(32, dtype=np.float32) - 12) / 8, 0, 1)[None, :, None]
        combined = (1 - blend) * raw[:-1, 32:] + blend * raw[1:, :32]
        logits, shift, amplitude, width = combined.reshape(-1, 4)[: len(samples)].T
        scores = expit(logits)
        indices = find_peaks(scores, distance=3)[0]
        neighbours = indices[:, None] + np.arange(-1, 2)
        mass = scores[neighbours]
        locations = neighbours + 0.5 * np.tanh(shift[neighbours])
        positions = step * (mass * locations).sum(axis=1) / np.maximum(mass.sum(axis=1), 1e-12)
        values = np.column_stack([positions, np.minimum(1, mass.sum(axis=1)), np.logaddexp(0, amplitude[indices]) * scale, (1 + 0.4 * np.tanh(width[indices])) * sigma])
        return values[(positions >= 0) & (positions <= len(signal) - 1)]

    def _detect_trace(self, trace):
        """Apply the neural count decision before optional continuous fitting."""
        proposals = self.proposals(trace=trace)
        centers, scores, heights, widths = proposals[proposals[:, 1] >= self.threshold].T
        if self.refine:
            sigma = trace.samples(self.kernel.sigma)
            scale = magnitude(self.kernel.amplitude, unit=trace.metadata.get("signal_unit"))
            signal = trace.signal / scale
            if self.width_mode == "adaptive":
                fitted = adaptive_events(signal=signal, centers=centers, scores=scores, sigma=sigma)
                return replace(fitted, amplitudes=fitted.heights * scale, baseline=fitted.baseline * scale, uncertainty=fitted.scales * scale)
            fitted = HybridDetector(locator=self, sigma=sigma, radius=0.5 * sigma).refine(signal=signal, positions=centers, scores=scores)
            flags = fitted.ambiguous.copy()
            # A broad single can look like a pair under a mis-specified width.
            # Compare the same samples and constant background in each model.
            boundaries = np.flatnonzero(np.diff(centers) > 10 * sigma) + 1
            for group in np.split(np.arange(len(centers)), boundaries):
                if len(group) != 2 or flags[group].any() or np.ptp(centers[group]) > 3 * sigma:
                    continue
                left = max(0, int(centers[group[0]] - 5 * sigma))
                right = min(len(signal), int(centers[group[-1]] + 5 * sigma) + 1)
                axis = np.arange(left, right)
                observed = signal[left:right]

                def residual(parameters):
                    """Evaluate a single positive pulse with adjustable width."""
                    center, height, width, background = parameters
                    return background + height * np.exp(-0.5 * ((axis - center) / width) ** 2) - observed

                background = fitted.baseline[left]
                single = least_squares(residual, [centers[group].mean(), max(0.0, observed.max() - background), sigma, background], bounds=([left, 0, 0.5 * sigma, -np.inf], [right, np.inf, 2 * sigma, np.inf]))
                pair = background + np.exp(-0.5 * ((axis[:, None] - fitted.positions[group]) / sigma) ** 2) @ fitted.heights[group]
                # The single has one fewer free parameter (four versus five).
                if not single.success or 2 * single.cost <= np.sum((pair - observed) ** 2) * len(axis) ** (1 / len(axis)):
                    flags[group] = True
            return replace(fitted, amplitudes=fitted.heights * scale, baseline=fitted.baseline * scale, uncertainty=fitted.scales * scale, ambiguous=flags)
        return Events(
            centers,
            heights,
            widths,
            scores,
            np.full_like(scores, np.nan),
            np.zeros(len(scores), bool),
            np.zeros_like(trace.signal),
        )

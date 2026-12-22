"""CPU inference for the experimental compact residual pulse detector."""

from dataclasses import replace
from pathlib import Path
import numpy as np
from scipy.special import expit
from scipy.signal import find_peaks
from ..core.acquisition import magnitude
from ..events import Detector, Events
from .deconvolution import deconvolve_peaks


class Compact(Detector):
    """Detect positive pulses on normalized traces without TensorFlow.

    Parameters
    ----------
    sparse : bool
        Boost proposals corroborated by sparse Gaussian deconvolution.
        This mode depends on the entire input window.
    amplitude_scale : float or quantity
        Size of one model amplitude unit in trace units. For physical data,
        supply a positive quantity compatible with the recording.
    path : path-like, optional
        Numeric archive produced by the candidate evaluation workflow.
        Defaults to the packaged model.

    Notes
    -----
    Widths are model-specific scales in samples. Confidence estimates a
    one-to-one match within two samples under the synthetic calibration
    distribution. Uncertainty is the predicted height scale, in input units.
    The convolution radius is 18 samples. Allow at least 19 for streaming
    peak detection. Use the default mode for reproducible chunk boundaries.
    """

    def __init__(self, *, sparse=False, amplitude_scale=1.0, path=None):
        self.sparse = sparse
        self.amplitude_scale = amplitude_scale
        self.path = Path(path) if path is not None else Path(__file__).parents[1] / "weights" / "compact.npz"
        with np.load(self.path, allow_pickle=False) as archive:
            self.layers = [(archive[f"w{i}"].astype(np.float32) * archive[f"s{i}"], archive[f"b{i}"]) for i in range(6)]
            mode = "fusion" if sparse else "neural"
            super().__init__(threshold=float(archive[mode + "_threshold"]))
            self.calibration = archive[mode + "_calibration"]

    @property
    def config(self):
        """Return portable detector settings."""
        return {"sparse": self.sparse, "amplitude_scale": self.amplitude_scale, "path": str(self.path)}

    def predict_raw(self, *, signals):
        """Return six untransformed channels per sample for a real (batch, samples) array."""
        signals = np.asarray(signals)
        if signals.ndim != 2 or min(signals.shape) < 1 or not np.isrealobj(signals) or not np.isfinite(signals).all():
            raise ValueError("Expected finite real traces of shape (batch, samples).")
        hidden = signals.astype(np.float32)[..., None]
        for index, (weight, bias) in enumerate(self.layers):
            radius = len(weight) // 2
            padded = np.pad(hidden, ((0, 0), (radius, radius), (0, 0)))
            windows = np.lib.stride_tricks.sliding_window_view(padded, len(weight), axis=1)
            features = windows.swapaxes(-1, -2).reshape(*hidden.shape[:2], -1)
            # Copy overlapping windows once so BLAS can use dense matrix multiplication.
            output = np.ascontiguousarray(features) @ weight.reshape(-1, len(bias)) + bias
            if index == 5:
                return output
            activation = output * expit(output)
            hidden = activation if index == 0 else hidden + activation

    def proposals(self, *, signal, raw):
        """Return unthresholded event proposals from one aligned model output."""
        logits, shift, height, width, baseline, scale = raw.T
        if self.sparse:
            padded = np.pad(signal - baseline, 32)
            support = deconvolve_peaks(signal=padded, sigma=5.0) - 32
            # Boost sparse support in log-odds space without double counting peaks.
            support = support[(support > 0) & (support < len(signal) - 1)]
            near = np.zeros(len(signal), bool)
            for delta in range(-2, 3):
                near[np.clip(support + delta, 0, len(signal) - 1)] = True
            logits = logits + 1.5 * near
        indices = find_peaks(logits)[0]
        return Events(indices + 0.5 * np.tanh(shift[indices]), np.logaddexp(0, height[indices]), 1 + 8 * expit(width[indices]), expit(logits[indices]), 0.01 + np.logaddexp(0, scale[indices]), np.zeros(len(indices), bool), baseline)

    def _detect_trace(self, trace):
        """Decode and calibrate the retained proposals."""
        scale = magnitude(self.amplitude_scale, unit=trace.metadata.get("signal_unit"))
        if scale <= 0:
            raise ValueError("amplitude_scale must be positive.")
        signal = trace.signal / scale
        raw = self.predict_raw(signals=signal[None, :])[0]
        events = self.proposals(signal=signal, raw=raw)
        events = events[events.confidence >= self.threshold]
        return replace(
            events,
            confidence=np.interp(events.confidence, *self.calibration),
            amplitudes=events.amplitudes * scale,
            baseline=events.baseline * scale,
            uncertainty=events.uncertainty * scale,
        )

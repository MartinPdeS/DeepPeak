"""Interchangeable event locators for numeric arrays and physical traces."""

from dataclasses import replace
import numpy as np
from TypedUnit import ureg
from scipy.signal import find_peaks, resample_poly, peak_widths
from scipy.ndimage import minimum_filter1d
from .core.acquisition import magnitude
from .events import Detector, Events
from .detection.deconvolution import deconvolve_peaks
from .detection.compact import Compact  # noqa: F401
from .detection.inverse import NeuralDeconvolution  # noqa: F401


class Prominence(Detector):
    """Detect positive peaks by absolute prominence and minimum separation."""

    def __init__(self, *, prominence, minimum_distance=1):
        self.prominence = prominence
        self.minimum_distance = minimum_distance

    def _detect_trace(self, trace):
        distance = trace.samples(self.minimum_distance)
        threshold = magnitude(self.prominence, unit=trace.metadata.get("signal_unit"))
        if threshold < 0 or distance <= 0:
            raise ValueError("Nonnegative prominence and positive separation required.")
        indices, properties = find_peaks(trace.signal, prominence=threshold, distance=np.ceil(distance - 1e-10))
        heights = properties["prominences"]
        widths = peak_widths(trace.signal, indices)[0] / np.sqrt(8 * np.log(2))
        baseline = np.interp(np.arange(trace.n_samples), indices, trace.signal[indices] - heights) if len(indices) else np.full(trace.n_samples, np.median(trace.signal))
        missing = np.full(len(indices), np.nan)
        return Events(
            indices.astype(float),
            heights,
            widths,
            missing,
            missing,
            np.zeros(len(indices), bool),
            baseline,
            metadata={"prominence": threshold, "width_estimate": "half-prominence Gaussian equivalent"},
        )


class Adaptive(Detector):
    """Estimate background noise from first differences and threshold prominence."""

    def __init__(self, *, threshold_sigma=5.0, minimum_distance=1):
        if not np.isfinite(threshold_sigma) or threshold_sigma <= 0:
            raise ValueError("A positive noise multiplier is required.")
        self.threshold_sigma = threshold_sigma
        self.minimum_distance = minimum_distance

    def _detect_trace(self, trace):
        differences = np.diff(trace.signal)
        noise = 1.4826 * np.median(abs(differences - np.median(differences))) / np.sqrt(2) if len(differences) else 0
        return Prominence(prominence=self.threshold_sigma * noise, minimum_distance=self.minimum_distance).detect(trace)


class Neural(Detector):
    """Apply a trained location model with an explicit uncalibrated score cutoff."""

    def __init__(self, *, model, score_threshold=0.4, name=None):
        super().__init__(model=model, threshold=score_threshold)
        if not 0 <= score_threshold <= 1:
            raise ValueError("Score threshold must be in [0,1].")
        self.name = name

    @classmethod
    def from_pretrained(cls, name="deeppeak-general", *, score_threshold=0.4):
        """Load a trusted shipped model by name."""
        return cls(model=Detector.from_pretrained(name).model, score_threshold=score_threshold, name=name)

    def _detect_trace(self, trace):
        if self.name == "deeppeak-flow" and trace.metadata.get("signal_unit"):
            if trace.sampling_rate is None or not np.isclose(1 / trace.dx, 125e6):
                raise ValueError("Physical flow inputs require a 125 MHz recording.")
            gain = magnitude(0.15 * ureg.volt, unit=trace.metadata["signal_unit"])
            background = np.median(trace.signal)
            reduced = resample_poly((trace.signal - background) / gain, 1, 6)
            result = self._infer(signals=reduced[None, :])[0]
            positions = result.positions * 6
            baseline = background + gain * np.interp(np.arange(trace.n_samples) / 6, np.arange(len(reduced)), result.baseline)
            return replace(
                result,
                positions=positions,
                baseline=baseline,
                amplitudes=result.amplitudes * gain,
                widths=result.widths * 6,
                uncertainty=result.uncertainty * gain,
            )
        if self.model.output_shape[-1] == 1:
            prediction = self.model(trace.signal[None, :, None], training=False).numpy()[0, :, 0]
            indices = find_peaks(prediction, height=self.threshold)[0]
            baseline = minimum_filter1d(trace.signal, size=51)
            missing = np.full(len(indices), np.nan)
            widths = peak_widths(prediction, indices)[0] / np.sqrt(8 * np.log(2))
            return Events(
                indices.astype(float),
                trace.signal[indices] - baseline[indices],
                widths,
                prediction[indices],
                missing,
                np.ones(len(indices), bool),
                baseline,
                metadata={"width_estimate": "score width, not physical pulse width"},
            )
        return super()._detect_trace(trace)


class Sparse(Detector):
    """Localize sparse Gaussian peaks and estimate their heights by local fitting."""

    def __init__(self, *, kernel, regularization=0.35):
        self.kernel = kernel
        self.regularization = regularization

    def _detect_trace(self, trace):
        from .events import HybridDetector

        sigma = trace.samples(self.kernel.sigma)
        centered = trace.signal - np.median(trace.signal)
        scale = np.max(abs(centered)) or 1
        indices = deconvolve_peaks(signal=centered / scale, sigma=sigma, regularization=self.regularization)
        return HybridDetector(locator=self, sigma=sigma).refine(signal=trace.signal, positions=indices)


class Hybrid(Detector):
    """Compose any event locator with an independent refinement strategy."""

    def __init__(self, *, locator, refiner):
        self.locator = locator
        self.refiner = refiner

    def _detect_trace(self, trace):
        return self.refiner.refine(trace=trace, candidates=self.locator.detect(trace))

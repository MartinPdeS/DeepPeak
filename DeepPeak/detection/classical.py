"""Public single-trace peak detection."""

import numpy as np
from numpy.typing import ArrayLike
from ..core.types import DetectionResult, Trace
from ..core.exceptions import InvalidConfigurationError
from ..utils.signal_processing import robust_sigma_from_diff
from .peak_locator import find_peaks_prominence, find_peaks_standard
from .triggers import BasePeakTrigger, HeightPeakTrigger, ProminencePeakTrigger, SigmaPeakTrigger


def detect_peaks(signal: Trace | ArrayLike, *, trigger: BasePeakTrigger) -> DetectionResult:
    """Locate events on one trace using a configured classical trigger.

    Parameters
    ----------
    signal : Trace or array-like of shape (n_samples,)
        Observed samples in acquisition order.
    trigger : HeightPeakTrigger, SigmaPeakTrigger or ProminencePeakTrigger
        Event criterion. Absolute levels use signal units. Sigma levels use
        the noise estimated from successive differences in the oriented signal.

    Returns
    -------
    DetectionResult
        Sample indices, observed peak values, event widths in samples and
        the settings used for detection.
    """
    values = signal.signal if isinstance(signal, Trace) else Trace(signal=signal).signal
    if isinstance(trigger, ProminencePeakTrigger):
        settings = {
            "min_prominence": trigger.min_prominence,
            "wlen": trigger.wlen,
            "pulse_polarity": trigger.pulse_polarity,
            "holdoff_samples": trigger.holdoff_samples,
        }
        peaks, properties = find_peaks_prominence(values, **settings)
        return DetectionResult(peaks=peaks, properties=properties, detection_kwargs=settings)

    if not isinstance(trigger, (HeightPeakTrigger, SigmaPeakTrigger)):
        raise TypeError("trigger must specify height, sigma or prominence.")
    settings = trigger.to_kwargs()
    if isinstance(trigger, SigmaPeakTrigger):
        settings.pop("sigma")
        oriented = -values if trigger.pulse_polarity == "negative" else values
        noise = robust_sigma_from_diff(oriented)
        baseline = float(np.median(oriented))
        settings["height"] = baseline + trigger.sigma * noise
        if trigger.hysteresis is not None:
            settings["hysteresis"] = baseline + trigger.hysteresis * noise
            if settings["hysteresis"] > settings["height"]:
                raise InvalidConfigurationError("hysteresis must be <= the resolved detection threshold.")
    peaks, properties = find_peaks_standard(values, **settings)
    if isinstance(trigger, SigmaPeakTrigger):
        settings.update(sigma=trigger.sigma, hysteresis_sigma=trigger.hysteresis)
    return DetectionResult(peaks=peaks, properties=properties, detection_kwargs=settings, threshold=settings["height"])

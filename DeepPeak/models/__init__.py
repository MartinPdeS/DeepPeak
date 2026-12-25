"""Public API for DeepPeak neural-network models.

TensorFlow-backed objects are imported on first access so that importing the
subpackage itself remains cheap and the public names stay in one place.
"""

from importlib import import_module
from typing import Any


__all__ = [
    "Joint",
    "Reference",
    "InstrumentModel",
    "Scientific",
    "Streaming",
    "WaveformV4",
    "WaveformV3",
    "leaderboard",
    "WaveformV2",
    "Sparse",
    "WaveformXL",
    "WaveformTiny",
    "Waveform",
    "DeepPeakNet",
    "BinaryIoU",
    "DenseNet",
    "ShapeAwarePulseLoss",
    "SmoothBinaryCrossentropy",
    "UNet1D",
    "WaveNet",
    "WeightedBinaryCrossentropy",
    "WeightedHuber",
    "ModelEvaluationResult",
    "plot_predictions",
    "TrainingConfig",
    "shape_aware_pulse_loss",
    "smooth_bce",
    "weighted_bce",
    "weighted_huber",
]


_EXPORTS = {
    "Joint": ("..joint", "Joint"),
    "Reference": ("..joint", "Reference"),
    "InstrumentModel": ("..instrument_model", "InstrumentModel"),
    "Scientific": ("..scientific", "Scientific"),
    "Streaming": ("..scientific", "Streaming"),
    "WaveformV4": ("..waveforms", "WaveformV4"),
    "leaderboard": ("..study", "leaderboard"),
    "WaveformV3": ("..waveforms", "WaveformV3"),
    "WaveformV2": ("..waveforms", "WaveformV2"),
    "Sparse": ("..waveforms", "Sparse"),
    "WaveformXL": ("..waveforms", "WaveformXL"),
    "WaveformTiny": ("..waveforms", "WaveformTiny"),
    "Waveform": ("..waveforms", "Waveform"),
    "DeepPeakNet": ("..multitask", "DeepPeakNet"),
    "BinaryIoU": ("metrics", "BinaryIoU"),
    "DenseNet": ("dense", "DenseNet"),
    "ShapeAwarePulseLoss": ("losses", "ShapeAwarePulseLoss"),
    "SmoothBinaryCrossentropy": ("losses", "SmoothBinaryCrossentropy"),
    "UNet1D": ("unet1d", "UNet1D"),
    "WaveNet": ("wavenet", "WaveNet"),
    "WeightedBinaryCrossentropy": ("losses", "WeightedBinaryCrossentropy"),
    "WeightedHuber": ("losses", "WeightedHuber"),
    "plot_predictions": ("plotting", "plot_predictions"),
    "ModelEvaluationResult": ("evaluation", "ModelEvaluationResult"),
    "TrainingConfig": ("training", "TrainingConfig"),
    "shape_aware_pulse_loss": ("losses", "shape_aware_pulse_loss"),
    "smooth_bce": ("losses", "smooth_bce"),
    "weighted_bce": ("losses", "weighted_bce"),
    "weighted_huber": ("losses", "weighted_huber"),
}


def __getattr__(name: str) -> Any:
    """Load a public neural-network symbol on demand."""

    try:
        module_name, attribute_name = _EXPORTS[name]
    except KeyError as error:
        raise AttributeError(f"module 'DeepPeak.models' has no attribute {name!r}") from error

    try:
        value = getattr(
            import_module(module_name if module_name.startswith(".") else "." + module_name, __name__),
            attribute_name,
        )
    except ModuleNotFoundError as error:
        if error.name in {"tensorflow", "sklearn"}:
            raise AttributeError(f"{name} requires the optional DeepPeak machine-learning dependencies. Install DeepPeak[ml].") from error
        raise

    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))

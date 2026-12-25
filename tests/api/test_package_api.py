import json
import subprocess
import sys

import DeepPeak
from DeepPeak import models


def test_top_level_public_api_exports_core_types():
    assert DeepPeak.DataSet.__name__ == "DataSet"
    assert DeepPeak.StandardDilutionSeries.__name__ == "StandardDilutionSeries"
    assert DeepPeak.FlashDilutionSeries.__name__ == "FlashDilutionSeries"
    assert DeepPeak.SignalGenerator.__name__ == "SignalGenerator"
    assert DeepPeak.NonstationaryGaussianNoise.__name__ == "NonstationaryGaussianNoise"
    assert DeepPeak.Pipeline.__name__ == "Pipeline"
    assert DeepPeak.Gaussian.__name__ == "Gaussian"
    assert DeepPeak.TwoLobeGaussian.__name__ == "TwoLobeGaussian"
    assert DeepPeak.TraceAnalyzer.__name__ == "TraceAnalyzer"
    assert DeepPeak.NeuralTraceAnalyzer.__name__ == "NeuralTraceAnalyzer"
    assert DeepPeak.DetectionConfig.__name__ == "DetectionConfig"
    assert DeepPeak.PlotConfig.__name__ == "PlotConfig"
    assert DeepPeak.SeriesConfig.__name__ == "SeriesConfig"
    assert DeepPeak.TraceConfig.__name__ == "TraceConfig"


def test_top_level_public_api_excludes_removed_series_exports():
    assert not hasattr(DeepPeak, "_BaseDilutionSeries")
    assert not hasattr(DeepPeak, "DilutionSeries")
    assert not hasattr(DeepPeak, "PeakCountSeries")
    assert not hasattr(DeepPeak, "SignalDatasetGenerator")
    assert not hasattr(DeepPeak, "WaveNetTraceAnalyzer")
    assert not hasattr(DeepPeak, "CNNTraceAnalyzer")


def test_generation_package_exposes_domain_modules():
    from DeepPeak.generation import DataSet
    from DeepPeak.generation import PeakCount
    from DeepPeak.generation import SignalGenerator
    from DeepPeak.generation import Gaussian
    from DeepPeak.generation import GaussianNoise

    assert DataSet.__name__ == "DataSet"
    assert PeakCount.__name__ == "PeakCount"
    assert SignalGenerator.__name__ == "SignalGenerator"
    assert Gaussian.__name__ == "Gaussian"
    assert GaussianNoise.__name__ == "GaussianNoise"


def test_neural_network_package_declares_lazy_public_api():
    assert models.__all__ == [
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


def test_top_level_api_declares_lazy_ml_exports():
    assert "WaveNet" in DeepPeak.__all__
    assert "UNet1D" in DeepPeak.__all__
    assert "DenseNet" in DeepPeak.__all__
    assert "ShapeAwarePulseLoss" in DeepPeak.__all__
    assert "SmoothBinaryCrossentropy" in DeepPeak.__all__
    assert "WeightedBinaryCrossentropy" in DeepPeak.__all__
    assert "WeightedHuber" in DeepPeak.__all__
    assert "shape_aware_pulse_loss" in DeepPeak.__all__
    assert "smooth_bce" in DeepPeak.__all__
    assert "weighted_bce" in DeepPeak.__all__
    assert "weighted_huber" in DeepPeak.__all__


def test_package_and_models_import_without_heavy_optional_stacks():
    script = """
import json
import sys
import DeepPeak
import DeepPeak.models
print(json.dumps({
    "matplotlib": "matplotlib" in sys.modules,
    "tensorflow": "tensorflow" in sys.modules,
}))
"""
    completed = subprocess.run(
        [sys.executable, "-c", script],
        check=True,
        capture_output=True,
        text=True,
    )

    assert json.loads(completed.stdout) == {
        "matplotlib": False,
        "tensorflow": False,
    }


def test_gallery_can_inspect_optional_models_without_tensorflow():
    """Backreference discovery probes training names even in skipped examples."""
    subprocess.run(
        [
            sys.executable,
            "-c",
            """
import sys
import DeepPeak as dp
sys.modules["tensorflow"] = None
assert dp.models.WaveformV3().to_fpga().latency > 0
for namespace in (dp, dp.models):
    assert getattr(namespace, "TrainingConfig", None) is None
assert getattr(dp.models, "WaveNet", None) is None
""",
        ],
        check=True,
    )

import numpy as np
import pytest

from DeepPeak import (
    DetectionResult,
    ProminencePeakTrigger,
    Trace,
    detect_peaks,
    Gaussian,
    GenerationConfig,
    HeightPeakTrigger,
    Pipeline,
    NeuralTraceAnalyzer,
    SignalGenerator,
    UniformCount,
)
from DeepPeak.analysis import StandardTraceAnalyzer


def test_pipeline_returns_canonical_detection_result():
    analyzer = StandardTraceAnalyzer(
        std_trigger=HeightPeakTrigger(height=0.5),
        sequence_length=5,
    )
    result = Pipeline(detector=analyzer).run([0.0, 0.0, 1.0, 0.0, 0.0])

    assert result.detection.peak_count == 1
    assert result.detection.peaks.tolist() == [2]
    assert result.trace.n_samples == 5


def test_pipeline_generates_and_analyzes_dataset():
    generator = SignalGenerator(sequence_length=32)
    analyzer = StandardTraceAnalyzer(
        std_trigger=HeightPeakTrigger(height=0.2),
        sequence_length=32,
    )
    pipeline = Pipeline(
        generator=generator,
        detector=analyzer,
        generation_config=GenerationConfig(
            sequence_length=32,
            noise_std=0.01,
            baseline_level=(0.0, 0.1),
            seed=12,
        ),
    )
    results = pipeline.generate_and_run(
        n_samples=3,
        kernel=Gaussian(amplitude=(1.0, 1.0), position=(16.0, 16.0), width=2.0),
        peak_count=UniformCount(bounds=(1, 1)),
    )

    assert len(results) == 3
    assert all(result.dataset is not None for result in results)


def test_pipeline_accepts_custom_detector_without_detector_keyword():
    class Detector:
        def detect(self, trace):
            from DeepPeak.core import DetectionResult

            return DetectionResult(peaks=np.array([0]))

    result = Pipeline(detector=Detector()).run(np.array([1.0, 0.0]))
    assert result.detection.peaks.tolist() == [0]


def test_direct_and_pipeline_share_measurements_and_settings():
    trace = Trace(signal=[0, 1, 0, 3, 0], dx=0.25)
    trigger = ProminencePeakTrigger(min_prominence=2.0, wlen=3)
    direct = detect_peaks(trace.signal, trigger=trigger)
    pipeline = Pipeline(
        detector=StandardTraceAnalyzer(std_trigger=trigger),
        analyzer=lambda trace, detection: (trace, detection),
    )
    result = pipeline.run(trace)
    assert result.record[0] is trace
    assert result.record[1] is result.detection
    assert direct.to_dict() == result.detection.to_dict()
    assert direct.detection_kwargs["min_prominence"] == 2.0
    assert direct.detection_kwargs["wlen"] == 3
    np.testing.assert_array_equal(direct.peak_indices, [3])
    np.testing.assert_array_equal(direct.peak_values, [3])
    np.testing.assert_array_equal(trace.coordinates(direct.peak_indices), [0.75])
    restored = DetectionResult.from_dict(direct.to_dict())
    np.testing.assert_array_equal(restored.width_samples, direct.width_samples)


def test_pipeline_propagates_detector_failure_once():
    calls = []

    class BrokenDetector:
        def detect(self, trace, **kwargs):
            calls.append(trace)
            raise TypeError("internal failure")

    with pytest.raises(TypeError, match="internal failure"):
        Pipeline(detector=BrokenDetector()).run([1])
    assert len(calls) == 1


def test_neural_pipeline_distinguishes_scores_from_observations_and_padding():
    class Model:
        sequence_length = 4

        def predict(self, *, signal):
            return np.array([0, 2, 0, 0, 0, 0, 5, 0]).reshape(signal.shape)

    trace = Trace(signal=[0, 7, 0, 0, 0])
    detector = NeuralTraceAnalyzer(Model(), cnn_trigger=HeightPeakTrigger(height=1))
    result = Pipeline(detector=detector).run(trace).detection
    np.testing.assert_array_equal(result.peak_indices, [1])
    np.testing.assert_array_equal(result.properties["peak_scores"], [2])
    np.testing.assert_array_equal(result.peak_values, [7])
    assert result.amplitudes is None

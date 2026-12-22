"""Public regression checks for localization, simulation and transfer."""

import numpy as np
import pytest
from DeepPeak import Benchmark, Detector, HybridDetector, Experiment, SignalCharacterizer
from DeepPeak.benchmarking import BenchmarkCase, evaluate_detector


def test_tolerance_is_part_of_assignment():
    """A distant false positive must not displace a valid match."""
    case = BenchmarkCase("noise", 0, np.zeros(40), np.array([10, 20]), np.ones(2))
    result = evaluate_detector("boundary", lambda signal: [1, 10], [case], tolerance=5)[0]
    assert result.precision == result.recall == result.f1 == 0.5
    assert result.timing_error == 0
    assert result.recall_low == result.recall_high == 0.5
    with pytest.raises(ValueError):
        evaluate_detector("bad", lambda signal: [-1], [case])


def test_hybrid_recovers_subsample_parameters_and_flags_blends():
    """Check individual amplitudes against known overlapping components."""
    samples = np.arange(128)
    centers = np.array([40.2, 47.6])
    amplitudes = np.array([1.0, 0.62])
    signal = 0.17 + np.exp(-0.5 * ((samples[:, None] - centers) / 5) ** 2) @ amplitudes
    detector = HybridDetector(locator=Detector())
    result = detector.refine(signal=signal, positions=[40, 48])
    np.testing.assert_allclose(result.positions, centers, atol=1e-5)
    np.testing.assert_allclose(result.amplitudes, amplitudes, atol=1e-5)
    np.testing.assert_allclose(result.reconstruct(), signal, atol=1e-5)
    assert not result.ambiguous.any()
    assert detector.refine(signal=signal, positions=[40, 40]).ambiguous.all()
    assert result.plot(signal=signal) is not None


def test_stream_boundaries_and_workers(tmp_path):
    """Cover both sides of chunk boundaries and a short final chunk."""
    signal = np.zeros(300, dtype="<f4")
    signal[[63, 128, 193, 296]] = 1
    source = tmp_path / "trace.bin"
    signal.tofile(source)
    detector = Detector()
    full = detector.detect(signal)
    rows = list(detector.stream(source=source, chunk_size=64))
    np.testing.assert_array_equal(np.concatenate([row.positions for row in rows]), full.positions)
    output = tmp_path / "events.csv"
    detector.write_csv(source=source, destination=output, chunk_size=64)
    assert len(output.read_text().splitlines()) == 5
    assert len(Experiment(detector).run(signals=[signal, signal], workers=2)) == 2
    assert detector.detect(signal[::2]).positions.size == 2


def test_profile_preserves_noise_and_arrival_rate():
    """Verify spectral scaling and average arrivals on independent simulated traces."""
    rng = np.random.default_rng(42)
    signal = rng.normal(0, 0.01, 32000)
    signal[100::400] += 1
    profile = SignalCharacterizer.from_trace(signal=signal, sampling_rate=1000, half_window=32, prominence=0.5)
    assert profile.rate == 2.5
    data = profile.generate(n_samples=256, sequence_length=1001, seed=33)
    assert data.labels.sum() == pytest.approx(640, rel=0.12)
    assert (data.signals - data.clean_signals).std() == pytest.approx(0.01, rel=0.08)
    other = profile.generate(
        n_samples=256,
        sequence_length=1001,
        seed=33,
        dead_time=4,
        step=0.01,
        shot_gain=100,
        saturation=0.8,
        drift=0.01,
    )
    np.testing.assert_array_equal(data.labels, other.labels)
    assert other.signals.max() <= 0.8
    with pytest.raises(ValueError):
        SignalCharacterizer.from_trace(signal=np.zeros(300), sampling_rate=10)


def test_resolution_grid():
    """Score the same traces with a single classical detector."""
    grid = Benchmark.resolution(detectors={"classical": Detector()}, traces=2)
    assert len(grid.run()) == 25


@pytest.mark.ml
def test_trained_models_and_chunk_alignment():
    """Load each shipped model and check neural inference across a chunk boundary."""
    pytest.importorskip("tensorflow")
    samples = np.arange(512)
    signal = np.exp(-0.5 * ((samples - 256) / 5) ** 2)
    for name in ("general", "overlap", "low-snr", "lite"):
        detector = Detector.from_pretrained("deeppeak-" + name)
        full = detector.detect(signal)
        assert np.min(abs(full.positions - 256)) < 2
        batches = list(detector.stream(source=signal, chunk_size=128))
        np.testing.assert_allclose(np.concatenate([row.positions for row in batches]), full.positions, atol=1e-4)


@pytest.mark.ml
def test_training_step():
    """Check a single optimizer step on seeded labelled pulses."""
    pytest.importorskip("tensorflow")
    from DeepPeak import Trainer

    trainer = Trainer(filters=4)
    signals, labels = trainer.simulate(count=4)
    model = trainer.fit(signals=signals, labels=labels, epochs=1)
    assert np.isfinite(model(signals).numpy()).all()


def test_empirical_kernel_fit():
    """Fit asymmetric pulses on their original grid."""
    kernel = np.array([0.0, 0.1, 0.55, 1.0, 0.75, 0.4, 0.0])
    signal = np.zeros(80)
    signal[27:34] = kernel
    signal[31:38] += 0.6 * kernel
    detector = HybridDetector(locator=Detector(), kernel=kernel)
    events = detector.refine(signal=signal, positions=[30.0, 34.0])
    np.testing.assert_allclose(events.amplitudes, [1, 0.6], atol=1e-5)
    np.testing.assert_allclose(events.reconstruct(), signal, atol=1e-5)
    assert len(events.to_dataframe()) == 2


def test_channel_correlation():
    """Check that event labels and requested background correlation are preserved."""
    signal = np.random.default_rng(39).normal(0, 0.01, 20000)
    signal[90::400] += 1
    profile = SignalCharacterizer.from_trace(signal=signal, sampling_rate=1e6)
    first, second = profile.generate_channels(gains=[1, 2], correlation=0.65, n_samples=80, sequence_length=512, seed=12)
    np.testing.assert_array_equal(first.labels, second.labels)
    np.testing.assert_allclose(first.clean_signals * 2, second.clean_signals)
    residuals = [(channel.signals - channel.clean_signals).ravel() for channel in (first, second)]
    assert np.corrcoef(residuals)[0, 1] == pytest.approx(0.65, abs=0.03)


@pytest.mark.ml
def test_onnx_export(tmp_path):
    """Compare two variable-length CPU batches with Keras."""
    pytest.importorskip("tensorflow")
    pytest.importorskip("tf2onnx")
    runtime = pytest.importorskip("onnxruntime")
    from DeepPeak import Trainer

    model = Detector.from_pretrained("deeppeak-lite").model
    path = tmp_path / "lite.onnx"
    Trainer(model=model).export_onnx(path=path)
    session = runtime.InferenceSession(str(path))
    for length in (128, 257):
        inputs = np.random.default_rng(42).normal(size=(2, length, 1)).astype("float32")
        actual = session.run(None, {session.get_inputs()[0].name: inputs})[0]
        np.testing.assert_allclose(actual, model(inputs), atol=2e-4, rtol=2e-5)


def test_parquet(tmp_path):
    """Read back streamed rows with absolute event positions."""
    pytest.importorskip("pyarrow")
    import pandas as pd

    signal = np.zeros(256)
    signal[[64, 172]] = 1
    output = tmp_path / "events.parquet"
    Detector().write_parquet(source=signal, destination=output, chunk_size=64)
    np.testing.assert_array_equal(pd.read_parquet(output).positions, [64, 172])


def test_minimum_length_benchmark():
    """Short acquisitions must still respect supported sampling bounds."""
    from DeepPeak.benchmarking import make_benchmark_dataset

    for case in make_benchmark_dataset(sequence_length=64, traces_per_level=3):
        assert np.all((case.peak_indices >= 0) & (case.peak_indices < 64))


@pytest.mark.ml
@pytest.mark.parametrize("name", ["flow", "photon"])
def test_specialized_detector_loads(name):
    """Check packaged domain models on the intended sample scale."""
    pytest.importorskip("tensorflow")
    locator = Detector.from_pretrained("deeppeak-" + name)
    result = locator.detect(np.exp(-0.5 * ((np.arange(128) - 64) / 5) ** 2))
    assert np.min(np.abs(result.positions - 64)) < 2


@pytest.mark.parametrize("sparse", [True, False])
def test_deconvolution_recovers_normalized_pulses(sparse):
    """Check odd lengths, quiet edges and known peak spacing."""
    from DeepPeak import deconvolve_peaks

    centers = np.array([32, 52, 90])
    signal = np.exp(-0.5 * ((np.arange(129) - centers[:, None]) / 5) ** 2).sum(axis=0)
    indices = deconvolve_peaks(signal=signal, sparse=sparse)
    np.testing.assert_allclose(indices, centers, atol=1)
    with pytest.raises(ValueError):
        deconvolve_peaks(signal=signal, sigma=0)

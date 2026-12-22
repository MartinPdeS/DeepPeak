"""Public trace, detection, training and experiment contracts."""

import numpy as np
import pytest
from TypedUnit import ureg
import DeepPeak as dp


@pytest.fixture
def recording():
    """Two positive pulses with known sub-sample centers and voltages."""
    samples = np.arange(128)
    signal = np.exp(-0.5 * ((samples[:, None] - [40.2, 54.1]) / 4.0) ** 2) @ np.array([0.1, 0.08])
    return dp.Trace(signal=signal * ureg.V, sampling_rate=10 * ureg.MHz)


def test_pipeline_regression_and_physical_thresholds(recording):
    result = dp.Pipeline(detector=dp.Detector()).run([0, 1, 0])
    assert result.detection.peak_count == 1
    detector = dp.detectors.Prominence(prominence=25 * ureg.mV, minimum_distance=200 * ureg.ns)
    events = dp.Pipeline(detector=detector).run(recording).detection
    np.testing.assert_array_equal(events.indices, recording.detect(detector).indices)
    other = dp.Trace(signal=recording.values.to("mV"), sampling_rate=1e7 * ureg.Hz)
    np.testing.assert_allclose(events.times.m_as("us"), [4, 5.4])
    np.testing.assert_allclose(events.amplitudes.m_as("mV"), other.detect(detector).amplitudes.m_as("mV"))
    assert len(events.filter(minimum_amplitude=90 * ureg.mV)) == 1
    assert len(events[events.amplitudes > 90 * ureg.mV]) == 1
    assert events.observed_values[1] > events.amplitudes[1]
    assert events.statistics()["count_rate"].m_as("Hz") == pytest.approx(2 / 12.8e-6)
    assert events.plot.amplitude_distribution().axes
    assert recording.plot.spectrum().axes
    assert dp.Trace.from_dict(recording.to_dict()).duration.m_as("us") == pytest.approx(12.8)
    with pytest.raises(ValueError):
        detector.detect([0, 1, 0])


def test_processing_history_and_stream(recording):
    result = recording.remove_baseline(window=6 * ureg.us).lowpass(cutoff=2 * ureg.MHz).normalize(method="zscore")
    assert len(result.metadata["history"]) == 3
    assert "history" not in recording.metadata
    assert "signal_unit" not in result.metadata
    assert result.signal.std() == pytest.approx(1)
    detector = dp.detectors.Prominence(prominence=10 * ureg.mV)
    chunks = list(detector.stream(source=recording, chunk_size=18))
    np.testing.assert_allclose(np.concatenate([batch.times.m_as("s") for batch in chunks]), detector.detect(recording).times.m_as("s"))
    for batch in chunks:
        assert len(batch.observed_values) == len(batch)


@pytest.mark.parametrize("variable", [True, False])
def test_composition(recording, variable):
    locator = dp.detectors.Prominence(prominence=10 * ureg.mV)
    refiner = dp.refiners.LeastSquares(kernel=dp.kernels.Gaussian(sigma=400 * ureg.ns), optimize_width=variable)
    detector = dp.detectors.Hybrid(locator=locator, refiner=refiner)
    events = detector.detect(recording)
    np.testing.assert_allclose(events.positions, [40.2, 54.1], atol=0.001)
    np.testing.assert_allclose(events.amplitudes.m_as("V"), [0.1, 0.08], atol=1e-5)
    assert np.max(abs(events.residuals())) < 1e-5
    assert events.plot.reconstruction().axes
    assert events.plot.residuals().axes
    sparse = dp.detectors.Sparse(kernel=dp.kernels.Gaussian(sigma=400 * ureg.ns))
    np.testing.assert_allclose(sparse.detect(recording).positions, events.positions, atol=0.01)


def test_csv_experiment(tmp_path):
    for dilution in (100, 200):
        path = tmp_path / f"dilution_{dilution}x_1.csv"
        path.write_text("Time,Channel A\n(ms),(V)\n\n1,0\n2,1\n3,0\n4,2\n5,0\n")
    trace = dp.Trace.from_csv(path)
    detector = dp.detectors.Prominence(prominence=0.5 * ureg.V)
    np.testing.assert_allclose(trace.detect(detector).times.m_as("ms"), [2, 4])
    series = dp.Experiment.from_folder(tmp_path)
    result = series.analyze(detector=detector, initial_concentration=1e8 * ureg.particle / ureg.mL)
    assert result.to_dataframe().count_rate.tolist() == pytest.approx([400, 400])
    assert result.plot.dilution_linearity().axes
    assert result.plot.coincidence(window=3 * ureg.ms).axes
    assert len(series.compare(detectors={"A": detector, "B": detector}).records) == 4


def test_profile_roundtrip(tmp_path):
    signal = np.random.default_rng(42).normal(0, 0.01, 10000)
    signal[100::400] += 1
    profile = dp.Trace(signal=signal * ureg.V, sampling_rate=1 * ureg.MHz).characterize(prominence=0.4 * ureg.V)
    path = tmp_path / "profile.json"
    profile.save(path)
    loaded = dp.SignalProfile.load(path)
    assert loaded.isolated_fraction == 1
    assert loaded.plot().axes
    assert len(loaded.width_distribution) == 25
    batch = dp.Simulator.from_profile(loaded).generate(n_traces=8)
    assert batch.signals.shape == (8, 1024)


def test_simulation_splits_and_benchmark():
    simulator = dp.Simulator(sampling_rate=10 * ureg.MHz, duration=20 * ureg.us, seed=10)
    population = dp.Population(
        name="beads",
        arrival=dp.arrivals.Poisson(rate=100000 / ureg.second),
        kernel=dp.kernels.Gaussian(
            amplitude=dp.distributions.LogNormal(median=0.1 * ureg.V, log_sigma=0.2),
            sigma=dp.distributions.Uniform(minimum=200 * ureg.ns, maximum=400 * ureg.ns),
        ),
    )
    instrument = dp.Instrument(
        noise=[dp.noise.Gaussian(std=0.001 * ureg.V), dp.noise.Shot(gain=1000)],
        bandwidth=3 * ureg.MHz,
        bit_depth=12,
        voltage_range=(-1, 1) * ureg.V,
    )
    data = simulator.generate(n_traces=60, populations=[population], instrument=instrument)
    assert data.labels.sum() == sum(map(len, data.events))
    np.testing.assert_allclose(data.events[0].reconstruct(), data.clean_signals[0])
    data.acquisition = np.repeat(np.arange(20), 3)
    train, validation, test = data.split()
    assert [len(part) for part in (train, validation, test)] == [42, 9, 9]
    assert not set(train.acquisition) & set(validation.acquisition)
    locator = dp.detectors.Prominence(prominence=20 * ureg.mV)
    assert len(locator.detect(test)) == 9
    assert len(dp.Pipeline(detector=locator).run_dataset(test)) == 9
    benchmark = dp.Benchmark(detectors={"P": locator}, dataset=test, tolerance=500 * ureg.ns)
    report = benchmark.run()
    assert "P" in report.summary().index
    assert report.plot.precision_recall().axes
    grid = benchmark.sweep(snr_db=[10, 20], relative_separation=[1, 3], amplitude_ratio=[0.5, 1.0], repetitions=3)
    assert len(grid) == 8
    assert grid.plot.resolution_map(amplitude_ratio=1.0).axes


@pytest.mark.ml
@pytest.mark.parametrize("architecture", ["DeepPeakNet", "WaveNet", "DenseNet", "UNet1D"])
def test_train_models(tmp_path, architecture):
    pytest.importorskip("tensorflow")
    model = getattr(dp.models, architecture)()
    simulator = dp.Simulator(sampling_rate=1 * ureg.MHz, duration=128 * ureg.us)
    population = dp.Population(
        name="beads",
        arrival=dp.arrivals.Poisson(rate=3000 * ureg.Hz),
        kernel=dp.kernels.Gaussian(amplitude=1 * ureg.V, sigma=4 * ureg.us),
    )
    dataset = simulator.generate(n_traces=16, populations=[population])
    train, validation, test = dataset.split()
    trainer = dp.Trainer(model=model, batch_size=4)
    with pytest.raises(ValueError, match="disjoint"):
        trainer.fit(training=train, validation=train, epochs=1)
    result = trainer.fit(training=train, validation=validation, epochs=1, early_stopping=1)
    assert result.best_epoch == 1
    assert np.isfinite(result.history["val_loss"]).all()
    assert result.plot.learning_curves().axes
    assert result.plot.predictions(trace=test[0]).axes
    result.save(tmp_path / "trained")
    restored = dp.TrainingResult.load(tmp_path / "trained")
    np.testing.assert_allclose(restored.model(test.signals[..., None]), result.model(test.signals[..., None]), atol=1e-6)


def test_trace_and_events_round_trip(tmp_path, recording):
    """Preserve sub-sample coordinates, values and unit metadata without pickle."""
    recording.save(tmp_path / "trace.json")
    trace = dp.Trace.load(tmp_path / "trace.json")
    events = trace.detect(dp.detectors.Adaptive(threshold_sigma=4))
    events.save(tmp_path / "table.npz")
    restored = dp.Events.load(tmp_path / "table.npz")
    np.testing.assert_allclose(restored.times.m_as("s"), events.times.m_as("s"))
    np.testing.assert_allclose(restored.amplitudes.m_as("mV"), events.amplitudes.m_as("mV"))
    assert restored.plot().axes

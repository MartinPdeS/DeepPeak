"""Public joint inference, interval and visualization regression tests."""

import numpy as np
import pytest
import matplotlib.pyplot as plt
from TypedUnit import ureg
import DeepPeak as dp


@pytest.fixture
def pulses():
    """Two off-grid pulses with complementary amplitudes in synchronized channels."""
    grid = np.arange(128)
    centers = np.array([60.2, 68.2])
    heights = np.array([[1.0, 0.7], [0.3, 1.0]])
    signals = heights @ np.exp(-0.5 * ((grid - centers[:, None]) / 5) ** 2)
    return centers, heights, tuple(dp.Trace(signal=row, sampling_rate=2e6) for row in signals)


def test_precision(pulses):
    """Match the independent analytical Gaussian bound and verify channel gains."""
    times, heights, traces = pulses
    model = dp.models.Joint(noise_std=0.035)
    single = model.deconvolve(traces[0])
    joint = model.deconvolve(traces)
    oracle = dp.metrics.gaussian_bounds(samples=np.arange(128), centers=times, heights=heights[0], sigma=5, noise_std=0.035)
    np.testing.assert_allclose(single.covariance, oracle["covariance"], atol=1e-8)
    np.testing.assert_allclose(joint.times, times, atol=1e-6)
    np.testing.assert_allclose(joint.heights, heights, atol=1e-6)
    np.testing.assert_allclose(joint.covariance @ joint.fisher_information, np.eye(6), atol=1e-8)
    assert np.all(joint.cramer_rao[:4] < single.cramer_rao)
    assert joint.count_probabilities.sum() == pytest.approx(1)
    assert joint.converged and not joint.boundary
    assert len(joint.events) == 2
    for step in (1e-3, 1e-4, 1e-5):
        derivatives = []
        for delta in np.eye(6) * step:
            pair = []
            for point in (np.r_[times, heights.ravel()] + delta, np.r_[times, heights.ravel()] - delta):
                pair.append(point[2:].reshape(2, 2) @ np.exp(-0.5 * ((np.arange(128) - point[:2, None]) / 5) ** 2))
            derivatives.append(((pair[0] - pair[1]) / (2 * step)).ravel())
        matrix = np.array(derivatives) / 0.035
        np.testing.assert_allclose(matrix @ matrix.T, joint.fisher_information, atol=2e-5, rtol=1e-6)


def test_reference_and_limits(pulses):
    """Verify physical units, count selection, blank and invalid input handling."""
    times, _, traces = pulses
    trace = dp.Trace(signal=(2 + 100 * traces[0].signal) * ureg.mV, sampling_rate=2 * ureg.MHz)
    reference = dp.models.Reference(noise_std=3.5 * ureg.mV, baseline=2 * ureg.mV, sigma=2.5 * ureg.us, amplitude=100 * ureg.mV)
    result = reference.deconvolve(trace)
    np.testing.assert_allclose(result.times, times, atol=1e-5)
    np.testing.assert_allclose(result.heights, [[0.1, 0.07]], atol=1e-7)
    model = dp.models.Joint(noise_std=0.035, check_count=True)
    blank = model.deconvolve(dp.Trace(signal=np.zeros(128)))
    assert not len(blank.events) and np.all(blank.output == 0)
    with pytest.raises(ValueError):
        blank.plot_precision()
    for bad in (dp.Trace(signal=np.ones(32)), (traces[0], dp.Trace(signal=np.ones(128), sampling_rate=1e6))):
        with pytest.raises(ValueError):
            model.deconvolve(bad)
    for noise in (0, -1, 0.3, np.nan):
        with pytest.raises(ValueError):
            dp.models.Joint(noise_std=noise).deconvolve(traces[0])


def test_intervals_and_report(pulses, tmp_path):
    """Verify the finite-sample quantile, numerical traces and portable report."""
    times, heights, traces = pulses
    model = dp.models.Joint(noise_std=0.035)
    result = model.deconvolve(traces)
    calibration = dp.IntervalCalibration.fit(records=[(result, result.times + i * result.cramer_rao[:2], heights) for i in range(1, 10)], coverage=0.8)
    assert calibration.multiplier == pytest.approx(8.0)
    with pytest.raises(ValueError):
        calibration.radii(result=model.deconvolve(traces[0]))
    with pytest.raises(ValueError):
        dp.IntervalCalibration.fit(records=[(result, times, heights)])
    figure = result.plot(channel=1)
    np.testing.assert_allclose(figure.axes[1].lines[0].get_ydata(), result.output[1])
    np.testing.assert_allclose(figure.axes[2].lines[-1].get_ydata(), result.residual[1] / 0.035)
    assert result.report(path=tmp_path / "report.html").read_text().count("data:image/svg+xml") == 4
    for view in (figure, result.plot_precision(), result.plot_uncertainty(calibration=calibration)):
        view.canvas.draw()
        plt.close(view)


def test_inspection(pulses):
    """Confirm literal neural output and the interactive sample range."""
    result = dp.models.Scientific(response="gaussian", noise_std=0.035).deconvolve(pulses[2][0])
    figure = result.plot_inspection(target=result.output, interactive=True)
    figure.sample_range.set_val((30, 90))
    assert figure.axes[0].get_xlim() == (30, 90)
    np.testing.assert_array_equal(figure.axes[1].lines[0].get_ydata(), result.output)
    plt.close(figure)


def test_controls_and_distillation():
    """Use separate calibration controls and export a quantized student."""
    samples = np.arange(80)
    controls = 3 + 100 * np.exp(-0.5 * ((samples - 40) / 5) ** 2) + np.random.default_rng(16).normal(0, 2, (16, 80))
    instrument = dp.Instrument.calibrate(signals=controls, sampling_rate=2e6)
    assert instrument.calibration.diagnostics["width_cv"] < 0.1
    assert dp.models.Scientific.from_instrument(instrument=instrument).sigma == pytest.approx(5, abs=0.2)
    pytest.importorskip("tensorflow")
    train, _, test = instrument.simulate(n_signals=40, seed=188).split()
    model = dp.models.WaveformV4.train(dataset=train, profile="nano", steps=2, scientific_teacher=True)
    assert model.to_fpga().latency > 0
    assert np.isfinite(model.deconvolve(test[0]).output).all()


def test_wide_pulses():
    """Resample the proposal only and retain the original grid for precision."""
    width = 32.5
    times = [230, 282]
    grid = np.arange(512)
    observed = np.exp(-0.5 * ((grid[:, None] - times) / width) ** 2) @ [1, 0.7]
    result = dp.models.Joint(noise_std=0.035, sigma=width).deconvolve(dp.Trace(signal=observed), count=2)
    np.testing.assert_allclose(result.times, times, atol=1e-5)
    oracle = dp.metrics.gaussian_bounds(samples=grid, centers=times, heights=[1, 0.7], sigma=width, noise_std=0.035)
    np.testing.assert_allclose(result.cramer_rao, oracle["std"], rtol=1e-5)


def test_mismatch_and_channel_calibration(pulses):
    """Report unmodelled background and accept independent physical channel scales."""
    _, _, traces = pulses
    measurements = tuple(dp.Trace(signal=t.signal * 100 * ureg.mV, sampling_rate=1 * ureg.MHz) for t in traces)
    result = dp.models.Joint(noise_std=(3 * ureg.mV, 4 * ureg.mV), amplitude=100 * ureg.mV).deconvolve(measurements, count=2)
    assert not result.diagnostics["review"]
    np.testing.assert_allclose(np.diag(result.correlation), 1)
    incorrect = dp.models.Reference(noise_std=0.035).deconvolve(traces[0], count=0)
    assert incorrect.diagnostics["mismatch"]


def test_bootstrap_precision(pulses):
    """Check noise scaling against the linearized known-count high-SNR limit."""
    result = dp.models.Joint(noise_std=0.012).deconvolve(pulses[2][0], count=2)
    draws = result.bootstrap(trials=192, seed=625)
    assert (draws["count"] == 2).all()
    np.testing.assert_allclose(draws[["t1", "t2", "A1_C1", "A2_C1"]].std(), result.cramer_rao, rtol=0.22)
    assert draws.A1_C1.corr(draws.A2_C1) < -0.8
    figure = result.plot_tradeoff(draws=draws)
    figure.canvas.draw()
    plt.close(figure)


def test_clipped_cluster(pulses):
    """Report a saturated plateau even if the Gaussian fit converges."""
    samples = pulses[2][0].signal
    result = dp.models.Joint(noise_std=0.035).deconvolve(dp.Trace(signal=np.minimum(samples, 1.0)))
    assert result.diagnostics["flat_top"] and result.diagnostics["review"]


def test_mixed_physical_units(pulses, tmp_path):
    """Preserve independent dimensions in time, uncertainty, tables and HTML."""
    times, heights, traces = pulses
    measured = tuple(dp.Trace(signal=t.signal * scale, sampling_rate=2 * ureg.MHz) for t, scale in zip(traces, (100 * ureg.mV, 20 * ureg.nA)))
    model = dp.models.Joint(noise_std=(3500 * ureg.uV, 0.7 * ureg.nA), amplitude=(0.1 * ureg.V, 20 * ureg.nA), sigma=2500 * ureg.ns, sampling_rate=2000 * ureg.kHz)
    result = model.deconvolve(measured)
    np.testing.assert_allclose(result.arrival_times.m_as("us"), times / 2, atol=1e-6)
    np.testing.assert_allclose(result.amplitudes[1].m_as("nA"), 20 * heights[1], atol=1e-5)
    np.testing.assert_allclose(result.deconvolved[0].m_as("mV"), result.output[0] * 1000)
    timing, levels = result.uncertainties()
    np.testing.assert_allclose(timing.m_as("ns"), result.cramer_rao[:2] * 500)
    np.testing.assert_allclose(levels[1].m_as("nA"), result.cramer_rao[-2:] * 1e9)
    options = dict(time_unit=ureg.us, signal_unit=(ureg.mV, ureg.nA))
    frame = result.event_table(**options)
    np.testing.assert_allclose(frame["Channel 2 (nA)"], heights[1] * 20)
    np.testing.assert_allclose(frame["Time (µs)"], times / 2)
    html = result.report(path=tmp_path / "physical.html", **options).read_text()
    assert "Time (µs)" in html and "Channel 2 (nA)" in html
    figure = result.plot(channel=1, time_unit="us", signal_unit="nA")
    np.testing.assert_allclose(figure.axes[0].lines[0].get_ydata(), traces[1].signal * 20)
    np.testing.assert_allclose(figure.axes[0].lines[0].get_xdata(), np.arange(128) / 2)
    plt.close(figure)
    truth = (heights[0] * 100 * ureg.mV, heights[1] * 20 * ureg.nA)
    calibration = dp.IntervalCalibration.fit(records=[(result, times * 0.5 * ureg.us, truth)] * 9, coverage=0.8)
    assert calibration.multiplier < 1e-4


def test_require_physical_units(pulses):
    """Reject missing or incompatible acquisition and detector calibration units."""
    signal = pulses[2][0].signal * 100 * ureg.mV
    for rate in (2e6, 2 * ureg.us):
        with pytest.raises(ValueError, match="sampling_rate"):
            dp.Trace(signal=signal, sampling_rate=rate)
    trace = dp.Trace(signal=signal, sampling_rate=2 * ureg.MHz)
    for cls in (dp.models.Joint, dp.models.Reference, dp.models.Scientific, dp.models.Streaming):
        for name, value in [("noise_std", 0.0035), ("noise_std", 1 * ureg.mA), ("amplitude", 0.1), ("baseline", 0.01), ("sampling_rate", 2e6)]:
            settings = dict(amplitude=100 * ureg.mV, noise_std=3.5 * ureg.mV)
            settings[name] = value
            with pytest.raises(ValueError, match=name):
                cls(**settings).deconvolve(trace)
    result = dp.models.Scientific(amplitude=0.1 * ureg.V, noise_std=0.0035 * ureg.V).deconvolve(trace)
    with pytest.raises(ValueError, match="target"):
        result.plot_inspection(target=trace.signal)
    figure = result.plot_inspection(target=signal, time_unit=ureg.us, signal_unit=ureg.mV, interactive=True)
    figure.sample_range.set_val((20, 80))
    np.testing.assert_allclose(figure.axes[-2].get_xlim(), (10, 40))
    np.testing.assert_allclose(figure.axes[1].lines[1].get_ydata(), signal.m_as("mV"))
    plt.close(figure)

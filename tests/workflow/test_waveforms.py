"""Public waveform, calibration, simulation and deployment contracts."""

import matplotlib.pyplot as plt
import numpy as np
import pytest
from TypedUnit import ureg
import DeepPeak as dp


@pytest.mark.parametrize("model,latency", [(dp.models.WaveformTiny, 61), (dp.models.Waveform, 66), (dp.models.WaveformXL, 71)])
@pytest.mark.parametrize("sigma", [4.0, 5.0, 6.0])
def test_direct_samples_and_width(model, latency, sigma):
    samples = np.arange(150)
    observed = np.exp(-0.5 * ((samples - 70) / sigma) ** 2)
    trace = dp.Trace(signal=observed * 100 * ureg.mV, sampling_rate=2 * ureg.MHz)
    network = model(amplitude=0.1 * ureg.V, sigma=sigma / 2 * ureg.us)
    result = network.deconvolve(trace)
    core = network.to_fpga(sampling_rate=2 * ureg.MHz)
    assert core.latency == latency
    words = core.run(adc=np.floor(observed * 4096 + 0.5).astype(int))
    np.testing.assert_allclose(result.deconvolved.m_as("mV"), words["waveform"][latency:] * 100 / 4096)
    assert abs(result.output.argmax() - 70) <= 1
    assert 0.075 < result.output.max() < 0.125
    assert result.diagnostics["residual_rms"] < 0.05
    assert np.all(result.uncertainty.m_as("mV") >= 0)
    assert np.all((result.confidence >= 0) & (result.confidence <= 1))
    events = result.detect(threshold=30 * ureg.mV)
    assert len(events) == 1
    assert abs(events.times.m_as("us")[0] - 35) <= 0.5
    np.testing.assert_allclose((result.residual + result.reconvolved).m_as("V"), trace.signal, atol=1e-14)


def test_instrument_references_and_diagnostic_figure():
    rng = np.random.default_rng(527)
    x = np.arange(100)
    centers = rng.uniform(45, 54, (20, 1))
    controls = 6 + rng.uniform(90, 150, (20, 1)) * np.exp(-0.5 * ((x - centers) / 4.5) ** 2) + rng.normal(size=(20, 100))
    calibration = dp.Calibration.from_pulses(signals=controls * ureg.mV, sampling_rate=2 * ureg.MHz)
    assert abs(calibration.sigma - 4.5) < 0.08
    assert abs(calibration.asymmetry) < 0.03
    assert calibration.noise_psd.shape == calibration.frequency.shape
    assert abs(np.median(calibration.background) - 0.006) < 0.0004
    network = dp.models.Waveform.from_calibration(calibration=calibration)
    trace = dp.Trace(signal=controls[0] * ureg.mV, sampling_rate=2 * ureg.MHz)
    result = network.deconvolve(trace)
    assert abs(network.to_fpga().sigma - calibration.sigma) < 0.002
    for figure in (calibration.plot(), result.plot(show_uncertainty=True)):
        assert len(figure.axes) >= 3
        plt.close(figure)
    with pytest.raises(ValueError, match="sampling rates"):
        network.deconvolve(dp.Trace(signal=controls[0] * ureg.mV, sampling_rate=4 * ureg.MHz))
    with pytest.raises(ValueError):
        dp.Calibration.from_pulses(signals=np.zeros((3, 100)), sampling_rate=2e6)


def test_conditioning_improves_mismatched_response():
    rng = np.random.default_rng(9375)
    x = np.arange(128)
    errors = []
    for width in (4, 6):
        for _ in range(24):
            centers = rng.uniform(47, 64) + np.array([0, 8])
            distance = x[:, None] - centers
            heights = rng.uniform(0.5, 1.25, 2)
            signal = np.exp(-0.5 * (distance / width) ** 2) @ heights
            target = np.exp(-0.5 * (distance / (0.3 * width)) ** 2) @ heights
            trace = dp.Trace(signal=signal + rng.normal(0, 0.035, len(x)))
            errors.append([np.mean((dp.models.Waveform(sigma=s).deconvolve(trace).output - target) ** 2) for s in (width, 5)])
    aware, fixed = np.mean(errors, axis=0)
    assert aware < fixed * 0.35


def test_reproducible_paired_report():
    models = [dp.models.Waveform(), dp.models.Sparse()]
    study = dp.Benchmark(models=models, trials=4, pulse_width=(5,), separation=(4, 14))
    report = study.run()
    assert report.table.equals(study.run().table)
    assert report.table.joint.iloc[-2] > report.table.joint.iloc[0]
    for plot in (report.plot_resolution, report.plot_timing_error, report.plot_amplitude_error, report.plot_robustness, report.plot_pareto):
        plt.close(plot())
    plt.close(report.heatmap(model="standard"))
    comparison = dp.compare(trace=dp.Trace(signal=np.exp(-0.5 * ((np.arange(100) - 50) / 5) ** 2)), models=models)
    plt.close(comparison.plot())
    assert len(comparison) == 2


@pytest.mark.parametrize("kernel", [dp.pulses.Gaussian(sigma=2e-6), dp.pulses.Lorentzian(sigma=2e-6), dp.pulses.Asymmetric(sigma=2e-6), dp.pulses.ExGaussian(sigma=2e-6), dp.pulses.Measured(sigma=2e-6, response=[0, 0.5, 1, 0.4, 0], samples_per_sigma=1)])
def test_electronics_and_truth(kernel):
    setup = dp.Simulation(sampling_rate=2 * ureg.MHz, duration=100 * ureg.us, pulse=kernel, events=dp.events.Poisson(rate=80000), noise=[dp.noise.White(), dp.noise.Pink(), dp.noise.BaselineDrift(), dp.noise.Ringing()], adc=dp.ADC(bits=8, voltage_range=(-0.5, 0.5)))
    data = setup.generate(size=4)
    np.testing.assert_array_equal(data.signals, setup.generate(size=4).signals)
    assert data.signals.shape == (4, 200)
    assert abs(data.signals).max() <= 0.5
    assert data.clean_signals.max() > 0.5
    assert data.labels.sum() == sum(map(len, data.events))
    levels = (data.signals + 0.5) * 255
    np.testing.assert_allclose(levels, np.rint(levels))


def test_hardware_precision_and_limits(tmp_path):
    model = dp.models.Waveform()
    adc = np.rint(4096 * np.exp(-0.5 * ((np.arange(120) - 50) / 5) ** 2)).astype(int)
    core = model.select_precision(adc=adc, max_rmse=5, clock_frequency=100 * ureg.MHz)
    assert core.report()["latency_ns"] == core.latency * 10
    assert model.to_fpga().compare_arithmetic(adc=adc)["rmse"] < 15
    direct = model.to_fpga().run(adc=adc)["waveform"][66:]
    compressed = core.run(adc=adc)["waveform"][core.latency :]
    assert np.mean((direct - compressed) ** 2) <= 25
    core.export(directory=tmp_path)
    assert "10.000" in (tmp_path / "axis.xdc").read_text()
    for parameters in ({"sigma": 3}, {"weight_bits": 3}, {"clock_frequency": 0}, {"prune": -1}):
        with pytest.raises(ValueError):
            dp.fpga.Pipeline(model="standard", **parameters)
    with pytest.raises(ValueError):
        dp.models.Sparse().to_fpga()
    with pytest.raises(ValueError):
        model.select_precision(adc=np.zeros(60, int), max_rmse=1)


def test_channel_reduction_and_calibration_rate():
    model = dp.models.Waveform(sampling_rate=2e6)
    reduced = model.to_fpga(drop_channels=1)
    assert reduced.parameter_count < model.to_fpga().parameter_count
    assert reduced.layers[0].weights.shape[-1] == 9
    assert reduced.layers[-1].weights.shape[1] == 9
    assert reduced.run(adc=np.arange(128))["valid"].sum() == 128
    with pytest.raises(ValueError):
        model.to_fpga(sampling_rate=1e6)
    with pytest.raises(ValueError):
        model.to_fpga(drop_channels=10)
    with pytest.raises(ValueError):
        model.to_fpga(prune=127)


def test_noise_calibration_integer_equivalence():
    model = dp.models.Waveform(amplitude=100 * ureg.mV, noise_std=6 * ureg.mV, sigma=5.5)
    core = model.to_fpga()
    assert core.noise_ratio == pytest.approx(0.06)
    assert core.report()["noise_sha256"]
    adc = np.rint(4100 * np.exp(-0.5 * ((np.arange(100) - 51) / 5.5) ** 2)).astype(int)
    trace = dp.Trace(signal=adc / 4096 * 100 * ureg.mV)
    result = model.deconvolve(trace)
    np.testing.assert_allclose(core.run(adc=adc)["waveform"][core.latency :], result.output * 4096 / 0.1)
    with pytest.raises(ValueError):
        dp.models.Waveform(noise_std=0.12).to_fpga()

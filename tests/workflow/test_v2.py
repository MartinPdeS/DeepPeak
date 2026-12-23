"""Waveform V2 numerical, event readout and information checks."""

import numpy as np
import pytest
from TypedUnit import ureg
import DeepPeak as dp


def test_parabolic_readout_preserves_raw_samples_and_units():
    grid = np.arange(13)
    values = np.maximum(0, 130 - 40 * (grid - 6.25) ** 2)
    trace = dp.Trace(signal=values * ureg.mV, sampling_rate=2 * ureg.MHz)
    result = dp.WaveformResult(trace=trace, output=trace.signal.copy(), scale=0.15, baseline=0, model="standard", sigma=5)
    raw = result.detect(interpolate=False)
    refined = result.events
    np.testing.assert_array_equal(raw.positions, [6])
    np.testing.assert_allclose(raw.amplitudes.m_as("mV"), [127.5])
    np.testing.assert_allclose(refined.amplitudes.m_as("mV"), [130])
    np.testing.assert_allclose(refined.times.m_as("us"), [3.125])
    np.testing.assert_array_equal(result.output, trace.signal)
    result.output[7] = result.output[6]
    np.testing.assert_array_equal(result.events.positions, [6])
    assert len(result.detect(threshold=140 * ureg.mV)) == 0


@pytest.mark.parametrize("sigma", [4, 5, 6])
def test_v2_stream_and_target(sigma):
    model = dp.models.WaveformV2(sigma=sigma, amplitude=100 * ureg.mV)
    core = model.to_fpga()
    assert core.latency == 66
    assert core.report()["target_ratio"] == model.target_ratio == 0.26
    samples = np.arange(128) - 64.25
    signal = np.exp(-0.5 * (samples / sigma) ** 2)
    result = model.deconvolve(dp.Trace(signal=100 * signal * ureg.mV))
    words = core.run(adc=np.floor(signal * 4096 + 0.5).astype(int))
    np.testing.assert_allclose(words["waveform"][core.latency :], result.output * 4096 / 0.1)
    target = np.exp(-0.5 * (samples / (0.26 * sigma)) ** 2)
    assert np.mean((result.output / 0.1 - target) ** 2) ** 0.5 < 0.035
    assert result.diagnostics["residual_rms"] < 0.04
    assert result.target_ratio == 0.26
    assert np.all(np.isfinite(result.uncertainty.m_as("mV")))
    assert np.all((0 <= result.ambiguity) & (result.ambiguity <= 1))
    np.testing.assert_allclose(result.events.positions, [64.25], atol=0.4)
    assert dp.models.WaveformV2(noise_std=0.03).to_fpga().noise_sha256 != dp.models.Waveform(noise_std=0.03).to_fpga().noise_sha256


def test_stream_readout_handles_fractional_peaks_gaps_and_plateaus():
    codes = np.array([0, 2, 18, 14, 0, 14, 18, 2, 0, 20, 20, 0, 15, 0, 0, 32767, 32766, 0])
    mask = np.ones(len(codes), bool)
    mask[13] = False
    words = dp.fpga.interpolate(waveform=codes, valid=mask, min_height=10)
    ticks = np.flatnonzero(words["valid"])
    np.testing.assert_array_equal(ticks, [16, 20, 29])
    np.testing.assert_array_equal(words["index"][ticks], ticks - 14)
    np.testing.assert_allclose(words["offset_q12"][ticks] / 4096, [0.3, -0.3, 0.5], atol=1 / 4096)
    np.testing.assert_allclose(words["height"][ticks], [18.9, 18.9, 36862], atol=1)
    assert not dp.fpga.interpolate(waveform=[3, 5])["valid"].any()
    for bad in ([-1], [32768], [1.2], []):
        with pytest.raises(ValueError):
            dp.fpga.interpolate(waveform=bad)


def test_gaussian_information_with_unknown_width_and_pedestal():
    samples = np.arange(100)
    parameters = np.array([43.3, 49.5, 1.1, 0.7, 5.1, 0.01])
    settings = dict(samples=samples, centers=parameters[:2], heights=parameters[2:4], sigma=parameters[4], noise_std=0.035)
    bounds = dp.metrics.gaussian_bounds(**settings, fit_width=True, fit_baseline=True)
    fixed = dp.metrics.gaussian_bounds(**settings)
    assert np.all(bounds["std"][:4] >= fixed["std"] - 1e-10)
    np.testing.assert_allclose(bounds["information"] @ bounds["covariance"], np.eye(6), atol=1e-9)
    for step in (1e-3, 1e-4, 1e-5):
        perturb = np.eye(6) * step
        models = []
        for shift in (-perturb, perturb):
            theta = parameters + shift
            pulse = np.exp(-0.5 * ((samples[:, None, None] - theta[None, :, :2]) / theta[None, :, 4:5]) ** 2)
            models.append((pulse * theta[None, :, 2:4]).sum(axis=2) + theta[:, 5])
        np.testing.assert_allclose((models[1] - models[0]) / (2 * step), bounds["jacobian"], atol=1e-8)
    with pytest.raises(ValueError):
        dp.metrics.gaussian_bounds(**dict(settings, centers=[50, 50]))
    with pytest.raises(ValueError):
        dp.metrics.gaussian_bounds(**dict(settings, samples=np.arange(3)))


def test_readout_and_benchmark_agree():
    report = dp.Benchmark(models=[dp.models.Waveform(), dp.models.WaveformV2()], trials=8, pulse_width=[5], separation=[8]).run()
    assert report.table.target_ratio.tolist() == [0.3, 0.26]
    assert report.table.timing.min() >= 0.75
    assert np.all(np.isfinite(report.table.coverage))


def test_registered_chain_reports_center_clock():
    core = dp.models.WaveformV2().to_fpga()
    assert core.report()["peak_latency"] == 81
    adc = np.rint(4096 * np.exp(-0.5 * ((np.arange(128) - 64.2) / 5) ** 2)).astype(int)
    words = core.run_peaks(adc=adc)
    ticks = np.flatnonzero(words["valid"])
    assert ticks.tolist() == [64 + 81]
    assert words["index"][ticks[0]] == 64
    assert abs(words["height"][ticks[0]] / 4096 - 1) < 0.1
    with pytest.raises(ValueError):
        dp.fpga.Pipeline().run_peaks(adc=adc)

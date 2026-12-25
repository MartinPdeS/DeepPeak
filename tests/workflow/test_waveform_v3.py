"""Public calibration, constrained selection and streaming waveform checks."""

import numpy as np
import pytest
from TypedUnit import ureg
import DeepPeak as dp


@pytest.fixture
def reference():
    """Simulate isolated 100 mV pulses and a slowly drifting pedestal."""
    x = np.arange(1280)
    values = 3 + x / 500 + 100 * np.exp(-0.5 * ((x % 80 - 40) / 5) ** 2) + np.random.default_rng(16).normal(0, 2, len(x))
    return dp.Trace(signal=values * ureg.mV, sampling_rate=2 * ureg.MHz)


def test_trace_calibration(reference):
    """Check recovery against known parameters, missing controls and drift."""
    calibration = dp.Calibration.from_trace(trace=reference)
    assert calibration.sigma == pytest.approx(5, abs=0.1)
    assert 0 < calibration.sigma_uncertainty < 0.1
    assert calibration.noise_rms == pytest.approx(0.002, abs=0.0005)
    assert calibration.baseline_drift > 0.001
    assert not calibration.changed(reference=calibration)
    x = np.arange(1280)
    shifted = dp.Calibration.from_trace(trace=dp.Trace(signal=np.exp(-0.5 * ((x % 80 - 40) / 6) ** 2), sampling_rate=2e6))
    assert shifted.changed(reference=calibration)
    with pytest.raises(ValueError, match="isolated"):
        dp.Calibration.from_trace(trace=dp.Trace(signal=np.zeros(200), sampling_rate=1e6))
    with pytest.raises(ValueError, match="sampling rate"):
        dp.Calibration.from_trace(trace=dp.Trace(signal=np.zeros(200)))


@pytest.mark.parametrize("profile,budget,delay", [("nano", 100, 50), ("standard", 400, 80), ("precision", 1200, 120)])
@pytest.mark.parametrize("width", [3, 5, 10])
def test_literal_heads(profile, budget, delay, width):
    """Compare every returned voltage to the same hardware samples."""
    x = np.arange(256)
    values = np.exp(-0.5 * ((x - 123) / width) ** 2)
    trace = dp.Trace(signal=values * ureg.V, sampling_rate=1 * ureg.MHz)
    network = dp.models.WaveformV3(profile=profile, sigma=width, amplitude=1 * ureg.V)
    result = network.deconvolve(trace)
    core = network.to_fpga()
    assert core.latency < delay and core.resources["nonzero_products"] < budget
    words = core.run(adc=np.floor(values * 4096 + 0.5).astype(int))
    for name in ("waveform", "high_resolution", "high_fidelity", "amplitude", "uncertainty"):
        voltage = result.deconvolved if name == "waveform" else getattr(result, name)
        np.testing.assert_array_equal(voltage.m_as("V") * 4096, words[name][core.latency :])
    if profile == "precision":
        assert abs(np.argmax(result.output) - 123) <= 1
        assert abs(result.amplitude.m_as("V")[123] - 1) < 0.15
        assert result.high_resolution.magnitude.sum() < result.high_fidelity.magnitude.sum()


def test_selection(reference):
    """Check deployed coefficients meet the constraints used in validation."""
    calibration = dp.Calibration.from_trace(trace=reference)
    limits = dp.fpga.Constraints(max_latency=80, max_multipliers=400, clock_frequency=90 * ureg.MHz)
    study = dp.Optimizer(calibration=calibration, constraints=limits).run(trials=12)
    model = study.best_model
    core = model.to_fpga()
    assert core.clock_frequency == 90e6 and core.resources["nonzero_products"] <= 400
    assert study.results.joint.max() > 0.6
    assert len(model.deconvolve(reference).events) >= 14
    with pytest.raises(ValueError, match="No feasible"):
        dp.Optimizer(calibration=calibration, constraints=dp.fpga.Constraints(max_latency=1)).run(trials=1)


def test_recovery_and_mismatch():
    """Require useful nominal and off-width recovery and low false splits."""
    rows = dp.models.leaderboard()
    precision = rows[(rows.model == "v3-precision") & (rows.noise == 0.035) & ~rows.weak & (rows.width == 5)]
    assert precision[precision.gap <= 0].extras.sum() == 0
    pairs = precision[precision.gap == 8]
    assert pairs.joint.min() > 0.4 and pairs[pairs.configured == 5].joint.item() > 0.85


def test_registered_height_alignment():
    """Strict peak words must carry the height head from the same sample."""
    core = dp.models.WaveformV3().to_fpga()
    samples = np.arange(512)
    adc = np.rint(4096 * np.exp(-0.5 * ((samples % 100 - 50) / 5) ** 2)).astype(int)
    words = core.run(adc=adc)
    peaks = core.run_peaks(adc=adc)
    ticks = np.flatnonzero(peaks["valid"])
    assert ticks.size == 5
    np.testing.assert_array_equal(ticks, peaks["index"][ticks] + core.latency + 15)
    np.testing.assert_array_equal(peaks["height"][ticks], words["amplitude"][ticks - 15])

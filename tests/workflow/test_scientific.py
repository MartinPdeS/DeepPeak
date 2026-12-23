"""Accuracy and units of the offline neural reference."""

import numpy as np
import pytest
from TypedUnit import ureg
import DeepPeak as dp


def test_overlapping_voltage_waveform():
    """Separate measured voltage, direct network samples and optional event readout."""
    grid = np.arange(211)
    distance = grid[:, None] - [40, 48, 119, 154]
    heights = [130, 110, 100, 150]
    signal = np.exp(-0.5 * (distance / 5) ** 2) @ heights + np.random.default_rng(42).normal(0, 3, len(grid))
    trace = dp.Trace(signal=(signal + 20) * ureg.mV, sampling_rate=2 * ureg.MHz)
    model = dp.models.Scientific(sigma=2.5 * ureg.us, noise_std=3 * ureg.mV, baseline=20 * ureg.mV, amplitude=150 * ureg.mV)
    result = model.deconvolve(trace)
    target = np.exp(-0.5 * (distance / 1.3) ** 2) @ heights
    voltage = result.deconvolved.m_as("mV").copy()
    assert np.mean((voltage - target) ** 2) ** 0.5 < 10
    assert np.mean(result.residual.m_as("mV") ** 2) ** 0.5 < 6
    assert np.allclose(result.events.positions, [40, 48, 119, 154], atol=1)
    assert len(result.detect(threshold=250 * ureg.mV).positions) == 0
    np.testing.assert_array_equal(result.deconvolved.m_as("mV"), voltage)
    assert result.diagnostics["iterations"] == 8
    assert result.estimated_kernel[25] == pytest.approx(1)
    assert np.allclose(result.local_width[[40, 119]], 5, atol=0.7)
    assert np.all(result.uncertainty.m_as("mV") >= 0)
    assert result.noise.m_as("mV") == pytest.approx(3)
    assert not np.array_equal(voltage, result.initial.m_as("mV"))


@pytest.mark.parametrize("sigma,phases,length", [(3, 1, 7), (5, 16, 513), (8, 2, 173), (40, 4, 4)])
def test_window_coverage(sigma, phases, length):
    """Cover both edges and cross the internal batch boundary on blank records."""
    trace = dp.Trace(signal=np.zeros(length), sampling_rate=1e6)
    result = dp.models.Scientific(sigma=sigma, phases=phases, noise_std=0.035).deconvolve(trace)
    assert result.output.shape == (length,)
    assert np.all(np.isfinite(result.output))
    assert not len(result.events.positions)


def test_scientific_width_mismatch():
    """Recover isolated events with two distinct widths and one nominal setting."""
    grid = np.arange(233)
    signal = np.exp(-0.5 * ((grid[:, None] - [65, 168]) / [4.4, 5.7]) ** 2).sum(1)
    result = dp.models.Scientific(noise_std=0.01).deconvolve(dp.Trace(signal=signal, sampling_rate=1e6))
    assert np.allclose(result.events.positions, [65, 168], atol=0.6)
    assert result.local_width[65] < result.local_width[168]
    with pytest.raises(ValueError):
        result.kernel_at(sample=-1)


def test_family_selection():
    """Only streaming profiles have a fixed-clock implementation."""
    for profile, name in zip(("nano", "standard", "precision"), ("v4-nano", "v4-standard", "v3-precision")):
        model = dp.models.Streaming(profile=profile)
        assert model.name == name
        assert model.to_fpga().model == name
    with pytest.raises(ValueError):
        dp.models.Scientific(phases=0)


def test_weak_doublets():
    """Measure direct sample error and weak-neighbour timing on new synthetic pairs."""
    rng = np.random.default_rng(10841)
    centers = rng.uniform(41, 49, (32, 1)) + [0, 8]
    distance = np.arange(96)[None, :, None] - centers[:, None]
    heights = np.array([1.0, 0.25])
    signals = np.exp(-0.5 * (distance / 5) ** 2) @ heights + rng.normal(0, 0.035, (32, 96))
    target = np.exp(-0.5 * (distance / 1.3) ** 2) @ heights
    trace = dp.Trace(signal=signals.ravel(), sampling_rate=1e6)
    for response in ("adaptive", "gaussian"):
        result = dp.models.Scientific(response=response, noise_std=0.035).deconvolve(trace)
        assert np.mean((result.output - target.ravel()) ** 2) ** 0.5 < 0.04
        neighbors = centers[:, 1] + 96 * np.arange(len(centers))
        assert np.mean(abs(neighbors[:, None] - result.events.positions).min(1) <= 2) > 0.75

"""Public continuous-time doublet readout and calibrated noise sweeps."""

import numpy as np
import pytest
from TypedUnit import ureg
import DeepPeak as dp


def test_variable_projection_and_units():
    """Compare the deployed two-column solve to independent linear least squares."""
    centers = np.array([54.3, 62.3])
    grid = np.arange(128)
    signal = np.exp(-0.5 * ((grid[:, None] - centers) / 5) ** 2) @ [150, 105] + np.random.default_rng(42).normal(0, 5.25, 128)
    trace = dp.Trace(signal=(signal + 20) * ureg.mV, sampling_rate=2 * ureg.MHz)
    model = dp.models.Scientific(response="gaussian", sigma=2.5 * ureg.us, noise_std=5.25 * ureg.mV, baseline=20 * ureg.mV, amplitude=150 * ureg.mV)
    result = model.deconvolve(trace)
    original = result.events
    waveform = result.output.copy()
    refined = result.refine_doublets()
    assert refined.refined.tolist() == [True, True]
    np.testing.assert_array_equal(result.output, waveform)
    np.testing.assert_array_equal(result.events.positions, original.positions)
    np.testing.assert_allclose(refined.events.positions, centers, atol=0.55)
    region = round(original.positions.mean()) + np.arange(-21, 22)
    basis = np.exp(-0.5 * ((region[:, None] - refined.events.positions) / 5) ** 2)
    reference = np.linalg.lstsq(basis, signal[region], rcond=None)[0]
    np.testing.assert_allclose(refined.events.amplitudes.m_as("mV"), reference, atol=1e-6)
    assert np.all(refined.height_radius.m_as("mV") > 0)
    assert np.all(refined.timing_radius > 0)


def test_refinement_guardrails():
    """Leave singles, truncated pairs, out-of-range noise and dense groups alone."""
    grid = np.arange(240)
    centers = [10, 18, 70, 122, 130, 138, 191, 199]
    signal = np.exp(-0.5 * ((grid[:, None] - centers) / 5) ** 2).sum(1)
    trace = dp.Trace(signal=signal)
    for noise in [0.002, 0.02]:
        result = dp.models.Scientific(response="gaussian", noise_std=noise).deconvolve(trace)
        refined = result.refine_doublets()
        assert len(refined.events) == len(result.events)
        assert not refined.refined[result.events.positions < 160].any()
        assert refined.refined.sum() == (0 if noise == 0.002 else 2)
        assert np.isnan(refined.timing_radius[~refined.refined]).all()
    for model in (dp.models.Scientific(), dp.models.Scientific(response="gaussian", sigma=4)):
        with pytest.raises(ValueError, match="five samples"):
            model.deconvolve(trace).refine_doublets()


def test_noise_sweep():
    """Resolve well-separated pairs more reliably at moderate noise."""
    result = dp.models.Scientific(response="gaussian", noise_std=0.035).deconvolve(dp.Trace(signal=np.zeros(128)))
    assert not result.refine_doublets().refined.any()
    scores = result.doublet_resolution(gaps=[10, 4], trials=24, seed=86210)
    assert scores.gap_samples.tolist() == [4, 10]
    assert scores.refined.iloc[1] > 0.8
    assert scores.refined.iloc[0] < 0.7
    assert (scores.lower <= scores.refined + 1e-12).all()
    assert (scores.upper >= scores.refined - 1e-12).all()
    with pytest.raises(ValueError):
        result.doublet_resolution(gaps=[0])

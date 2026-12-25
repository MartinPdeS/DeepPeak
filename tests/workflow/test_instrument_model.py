"""Instrument-specific learning on independent symmetric and asymmetric controls."""

import numpy as np
import pytest
from TypedUnit import ureg
import DeepPeak as dp


@pytest.fixture(scope="module")
def calibrated():
    """Generate isolated asymmetric positive controls at 2 MHz."""
    rng = np.random.default_rng(4137)
    grid = np.arange(6400)
    distance = (grid % 100 - 50) - np.repeat(rng.uniform(-0.45, 0.45, 64), 100)
    pulse = np.exp(-0.5 * (distance / np.where(distance < 0, 4, 6.5)) ** 2)
    values = 4 + np.repeat(rng.uniform(100, 155, 64), 100) * pulse + rng.normal(0, 2, len(grid))
    return dp.Instrument.from_trace(trace=dp.Trace(signal=values * ureg.mV, sampling_rate=2 * ureg.MHz))


@pytest.fixture(scope="module")
def trained(calibrated):
    """Use enough windows to test accuracy on unseen overlaps."""
    return calibrated.train(n_signals=131072, seed=21871)


def test_asymmetric_recovery(trained, calibrated):
    """Measure direct sample accuracy separately from the joint empirical fit."""
    grid = np.arange(256)
    positions = np.array([40.2, 110.3, 119.3, 195.1])
    heights = np.array([125, 145, 98, 105])
    distance = grid[:, None] - positions
    clean = np.exp(-0.5 * (distance / np.where(distance < 0, 4, 6.5)) ** 2) @ heights
    trace = dp.Trace(signal=(4 + clean + np.random.default_rng(933).normal(0, 2, 256)) * ureg.mV, sampling_rate=2 * ureg.MHz)
    result = trained.deconvolve(trace)
    # The Gaussian alignment convention shifts the centers of this split normal.
    truth = positions + 1.415
    target = np.exp(-0.5 * ((grid[:, None] - truth) / (trained.sigma * 0.26)) ** 2) @ heights
    waveform = result.deconvolved.m_as("mV").copy()
    assert np.mean((waveform - target) ** 2) ** 0.5 < 8
    assert np.mean(result.residual.m_as("mV") ** 2) ** 0.5 < 7
    assert np.all(result.uncertainty.m_as("mV") >= 0)
    np.testing.assert_allclose(result.events.positions, truth, atol=0.65)
    np.testing.assert_allclose(result.events.amplitudes.m_as("mV"), heights, rtol=0.1)
    assert np.all(result.events.uncertainty.m_as("mV") > 0)
    assert np.all(result.timing_uncertainty > 0)
    assert len(result.detect(threshold=500 * ureg.mV)) == 0
    np.testing.assert_array_equal(result.deconvolved.m_as("mV"), waveform)
    np.testing.assert_array_equal(trained.response, calibrated.calibration.response)
    assert not np.shares_memory(trained.response, calibrated.calibration.response)
    assert not trained.response.flags.writeable


def test_reproducibility_and_archive(calibrated, tmp_path):
    """Persist all calibration state independently of the training trace."""
    model = calibrated.train(n_signals=16384, seed=13)
    path = tmp_path / "frozen.npz"
    model.save(path)
    restored = dp.models.InstrumentModel.load(path)
    trace = calibrated.simulate(n_signals=1, seed=9811, event_count=2, separation=8)[0]
    for other in (restored, calibrated.train(n_signals=16384, seed=13)):
        np.testing.assert_allclose(model.deconvolve(trace).output, other.deconvolve(trace).output)
        assert other.sampling_rate == model.sampling_rate
        assert other.seed == model.seed


def test_validation(calibrated, trained):
    """Reject missing controls, wrong units and incompatible sampling rates."""
    with pytest.raises(ValueError):
        dp.Instrument().train()
    with pytest.raises(ValueError):
        calibrated.train(n_signals=0)
    with pytest.raises(ValueError, match="units"):
        trained.deconvolve(dp.Trace(signal=np.ones(128), sampling_rate=2e6))
    with pytest.raises(ValueError, match="rates"):
        trained.deconvolve(dp.Trace(signal=np.ones(128) * ureg.mV, sampling_rate=1 * ureg.MHz))
    with pytest.raises(ValueError, match="instrument"):
        dp.Benchmark(models=[trained]).run()


def test_blank_and_batch_boundary(trained):
    """A pulse spanning internal batches must be invariant to padding."""
    grid = np.arange(4097)
    values = trained.baseline + trained.scale * np.exp(-0.5 * ((grid - 2048) / 5) ** 2)
    full = trained.deconvolve(dp.Trace(signal=values * ureg.V, sampling_rate=2 * ureg.MHz))
    cropped = trained.deconvolve(dp.Trace(signal=values[1948:2148] * ureg.V, sampling_rate=2 * ureg.MHz))
    np.testing.assert_allclose(full.output[1998:2098], cropped.output[50:150], atol=1e-6)
    assert np.max(full.output[:1000]) < 0.03 * trained.scale

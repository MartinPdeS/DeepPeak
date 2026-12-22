"""Accuracy under Gaussian width errors with independent calibration data."""

import numpy as np
import pytest
import DeepPeak as dp
from TypedUnit import ureg


@pytest.mark.parametrize("sigma", [3.0, 5.0, 6.0, 7.0])
def test_isolated_calibration(sigma):
    """Recover the median width despite baseline shifts and two bad rows."""
    rng = np.random.default_rng(601)
    offsets = np.arange(128) - rng.uniform(43, 85, (23, 1))
    inputs = rng.uniform(0.5, 1.3, (23, 1)) * np.exp(-0.5 * (offsets / sigma) ** 2)
    inputs += rng.uniform(-0.1, 0.1, (23, 1)) + rng.normal(0, 0.025, inputs.shape)
    inputs[0] = 0
    inputs[1] = np.exp(-0.5 * (offsets[1] / 12) ** 2)
    kernel = dp.kernels.Gaussian.from_isolated(signals=inputs[:, ::-1] * ureg.mV, amplitude=1 * ureg.mV)
    assert abs(kernel.sigma - sigma) < 0.12
    assert kernel.amplitude == 1 * ureg.mV
    axis = np.arange(128) - 64
    pair = np.exp(-0.5 * ((axis + 4) / sigma) ** 2) + 0.7 * np.exp(-0.5 * ((axis - 4) / sigma) ** 2)
    events = dp.Trace(signal=pair * ureg.mV).detect(dp.detectors.NeuralDeconvolution(kernel=kernel))
    np.testing.assert_allclose(events.positions, [60, 68], atol=0.4)


@pytest.mark.parametrize("bad", [np.ones(64), np.ones((2, 128)), np.zeros((4, 128)), np.full((8, 128), np.inf), np.full((8, 128), 1j)])
def test_bad_references(bad):
    """Reject missing and unusable controls."""
    with pytest.raises(ValueError):
        dp.kernels.Gaussian.from_isolated(signals=bad)


def test_separated_groups():
    """Track local widths and preserve dimensional output and reconstruction."""
    samples = np.arange(256)
    values = np.exp(-0.5 * ((samples - 60) / 3.5) ** 2) + 1.2 * np.exp(-0.5 * ((samples - 170) / 6.7) ** 2)
    trace = dp.Trace(signal=values * 150 * ureg.mV, sampling_rate=2 * ureg.MHz)
    detector = dp.detectors.NeuralDeconvolution(kernel=dp.kernels.Gaussian(sigma=2.5 * ureg.us, amplitude=0.15 * ureg.volt), width_mode="adaptive")
    events = trace.detect(detector)
    np.testing.assert_allclose(events.positions, [60, 170], atol=0.001)
    np.testing.assert_allclose(events.widths, [3.5, 6.7], atol=0.001)
    np.testing.assert_allclose(events.amplitudes.m_as("mV"), [150, 180], atol=0.01)
    np.testing.assert_allclose(events.reconstruct(), trace.signal, atol=0.0002)
    assert detector.config["width_mode"] == "adaptive"


def test_duplicate_broad_pulse_and_resolved_doublet():
    """Reduce false splits without collapsing clearly resolved pairs."""
    rng = np.random.default_rng(2781)
    detector = dp.detectors.NeuralDeconvolution(width_mode="adaptive")
    fixed = dp.detectors.NeuralDeconvolution()
    splits = original = correct = 0
    for _ in range(32):
        samples = np.arange(128) - rng.uniform(48, 80)
        noise = rng.normal(0, 0.035, 128)
        broad = np.exp(-0.5 * (samples / 6) ** 2) + noise
        pair = np.exp(-0.5 * ((samples + 5) / 6) ** 2) + 0.7 * np.exp(-0.5 * ((samples - 5) / 6) ** 2) + noise
        original += int(len(fixed.detect(broad)) > 1)
        result = detector.detect(broad)
        splits += int(len(result) > 1)
        if result.metadata["proposal_count"] != len(result):
            assert np.isnan(result.confidence).all()
        events = detector.detect(pair)
        correct += int(len(events) == 2 and np.all(abs(events.positions + samples[0] - [-5, 5]) <= 2))
    assert splits <= 3 and original > splits + 10
    assert correct >= 28


def test_empty_and_invalid_modes():
    """Keep the original default and reject unsupported options."""
    detector = dp.detectors.NeuralDeconvolution(width_mode="adaptive")
    assert len(detector.detect(np.zeros(128))) == 0
    assert dp.detectors.NeuralDeconvolution().width_mode == "fixed"
    for keywords in (dict(width_mode="bogus"), dict(width_mode="adaptive", refine=False)):
        with pytest.raises(ValueError):
            dp.detectors.NeuralDeconvolution(**keywords)

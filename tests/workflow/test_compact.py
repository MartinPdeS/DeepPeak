"""Accuracy and deployment checks for the packaged compact detector."""

import numpy as np
import pytest
from TypedUnit import ureg
import DeepPeak as dp


@pytest.mark.parametrize("sparse", [False, True])
def test_localization_and_scaling(sparse):
    """Check fractional locations, units, calibration and amplitude error."""
    detector = dp.detectors.Compact(sparse=sparse)
    centers = np.array([35.0, 94.0, 105.0, 127.0, 185.0])
    signal = np.exp(-0.5 * ((np.arange(256) - centers[:, None]) / 4) ** 2).sum(axis=0)
    events = detector.detect(signal)
    np.testing.assert_allclose(events.positions, centers, atol=0.25)
    np.testing.assert_allclose(events.amplitudes, 1, atol=0.15)
    assert np.all((events.confidence >= 0) & (events.confidence <= 1))
    assert np.all(np.diff(detector.calibration, axis=1) >= 0)
    assert not len(detector.detect(np.zeros(128)))
    physical = dp.Trace(signal=signal * 150 * ureg.mV, sampling_rate=2 * ureg.MHz)
    scaled = physical.detect(dp.detectors.Compact(sparse=sparse, amplitude_scale=0.15 * ureg.volt))
    np.testing.assert_allclose(scaled.times.m_as("us"), events.positions / 2, atol=1e-4)
    np.testing.assert_allclose(scaled.amplitudes.m_as("mV"), events.amplitudes * 150, rtol=1e-4)
    np.testing.assert_allclose(scaled.baseline, events.baseline * 0.15, atol=1e-5)


def test_stream_boundaries():
    """Place events on both sides of successive stream cuts."""
    detector = dp.detectors.Compact()
    centers = np.array([31.2, 64.1, 97.0, 159.7, 193.0])
    signal = np.exp(-0.5 * ((np.arange(256) - centers[:, None]) / 4) ** 2).sum(axis=0)
    whole = detector.detect(signal)
    streamed = list(detector.stream(source=signal, chunk_size=32, context=19))
    np.testing.assert_allclose(whole.positions, centers, atol=0.4)
    for attribute in ("positions", "amplitudes", "confidence", "baseline"):
        np.testing.assert_allclose(np.concatenate([getattr(e, attribute) for e in streamed]), getattr(whole, attribute), atol=1e-5)


def test_batch_inputs():
    """Reject malformed input and preserve batch order for strided integer views."""
    detector = dp.detectors.Compact()
    signals = np.zeros((2, 256), dtype=int)
    signals[0, 40:51] = 1
    signals[1, 90:101] = 1
    batch = detector.predict_raw(signals=signals[:, ::2])
    assert batch.shape == (2, 128, 6)
    for i, signal in enumerate(signals):
        np.testing.assert_allclose(batch[i], detector.predict_raw(signals=signal[None, ::2].astype(float))[0], atol=1e-5)
    for bad in (np.array([]), np.empty((1, 0)), np.array([[np.inf]]), np.array([[1j]])):
        with pytest.raises(ValueError):
            detector.predict_raw(signals=bad)
    with pytest.raises(ValueError):
        dp.detectors.Compact(amplitude_scale=0).detect(signals[0])


def test_simulation_and_forward_loss():
    """Check fresh random batches, domain coverage and gradients on all pulse families."""
    tf = pytest.importorskip("tensorflow")
    from tools.train_next import simulate, pulse_loss

    rng = np.random.default_rng(42)
    kernel = np.exp(-0.5 * (np.arange(-30, 31) / 5) ** 2)
    easy, labels = simulate(rng=rng, count=64, difficulty=0)
    assert np.all(labels[:, :, 6] == 0)
    for row in labels:
        assert np.all(np.diff(np.flatnonzero(row[:, 0])) >= 19)
    hard, targets = simulate(rng=rng, count=64, kernel=kernel)
    assert set(targets[:, 0, 6]) == {0, 1, 2, 3}
    assert not np.array_equal(easy, hard)
    np.testing.assert_array_equal(easy, simulate(rng=np.random.default_rng(42), count=64, difficulty=0)[0])
    output = tf.Variable(tf.zeros((64, 128, 6)))
    with tf.GradientTape() as tape:
        loss = pulse_loss(tf.constant(targets), output)
    gradient = tape.gradient(loss, output).numpy()
    assert np.isfinite(gradient).all()
    assert np.all(abs(gradient).sum(axis=(0, 1)) > 0)

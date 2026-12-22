"""Neural deconvolution accuracy, unit conversion and training checks."""

import numpy as np
import pytest
from TypedUnit import ureg
import DeepPeak as dp


@pytest.mark.parametrize("model", ["unrolled", "unet", "set"])
def test_inverse_archive(model):
    """Check strided inputs, output channels and zero-signal behavior."""
    detector = dp.detectors.NeuralDeconvolution(model=model)
    source = np.arange(256).reshape(2, 128) % 2
    source[1] = 1
    output = detector.predict_windows(signals=source[:, ::2])
    assert output.shape == (2, 20 if model == "set" else 64, 4)
    for index, row in enumerate(source):
        np.testing.assert_allclose(output[index], detector.predict_windows(signals=row[None, ::2].astype(float))[0], atol=2e-4)
    for invalid in [np.ones(64), np.ones((2, 65)), np.ones((1, 64)) * np.nan, np.ones((1, 64)) * 1j]:
        with pytest.raises(ValueError):
            detector.predict_windows(signals=invalid)
    assert not len(detector.detect(np.zeros(128)))


def test_close_doublet():
    """Recover two locations from a trace with one noiseless maximum."""
    centers = np.array([60.0, 68.0])
    heights = np.array([1.0, 0.7])
    signal = (heights[:, None] * np.exp(-0.5 * ((np.arange(128) - centers[:, None]) / 5) ** 2)).sum(axis=0)
    assert np.count_nonzero(np.diff(np.sign(np.diff(signal))) < 0) == 1
    neural = dp.detectors.NeuralDeconvolution(refine=False).detect(signal)
    np.testing.assert_allclose(neural.positions, centers, atol=1.0)
    np.testing.assert_allclose(neural.amplitudes, heights, atol=0.25)
    fitted = dp.detectors.NeuralDeconvolution().detect(signal)
    np.testing.assert_allclose(fitted.positions, centers, atol=0.001)
    np.testing.assert_allclose(fitted.amplitudes, heights, atol=0.001)
    np.testing.assert_allclose(fitted.reconstruct(), signal, atol=0.0001)
    trace = dp.Trace(signal=signal * 120 * ureg.mV, sampling_rate=2 * ureg.MHz)
    detector = dp.detectors.NeuralDeconvolution(kernel=dp.kernels.Gaussian(sigma=2.5 * ureg.us, amplitude=0.12 * ureg.volt))
    events = trace.detect(detector)
    np.testing.assert_allclose(events.times.m_as("us"), centers / 2, atol=0.001)
    np.testing.assert_allclose(events.amplitudes.m_as("mV"), 120 * heights, atol=0.01)


def test_inverse_validation():
    """Reject invalid width, gain, thresholds and architecture names."""
    for settings in (dict(model="missing"), dict(threshold=np.nan), dict(threshold=0)):
        with pytest.raises(ValueError):
            dp.detectors.NeuralDeconvolution(**settings)
    for width, gain in ((1, 1), (21, 1), (5, 0)):
        with pytest.raises(ValueError):
            dp.detectors.NeuralDeconvolution(kernel=dp.kernels.Gaussian(sigma=width, amplitude=gain)).detect(np.zeros(128))


@pytest.mark.parametrize("architecture", ["unrolled", "unet", "set"])
def test_inverse_training(architecture):
    """Check all six loss terms can backpropagate through the network."""
    tf = pytest.importorskip("tensorflow")
    from tools.train_inverse import build_network, inverse_loss, simulate

    samples, target = simulate(rng=np.random.default_rng(99), count=64, difficulty=1.0)
    assert np.max(target[:, :, 0].sum(axis=1)) <= 20
    network = build_network(architecture=architecture)
    with tf.GradientTape() as tape:
        loss = inverse_loss(tf.constant(target), network(samples))
    gradients = tape.gradient(loss, network.trainable_weights)
    assert all(value is not None and np.isfinite(value.numpy()).all() for value in gradients)
    if architecture == "unrolled":
        assert not network.get_layer("instrument").trainable


def test_width_ambiguity():
    """Flag a wide single that mimics a doublet under an incorrect width."""
    axis = np.arange(128) - 64
    single = 1.2 * np.exp(-0.5 * (axis / 6) ** 2)
    detector = dp.detectors.NeuralDeconvolution()
    mismatch = detector.detect(single)
    assert len(mismatch) == 2 and mismatch.ambiguous.all()
    correct = dp.detectors.NeuralDeconvolution(kernel=dp.kernels.Gaussian(sigma=6)).detect(single)
    np.testing.assert_allclose(correct.positions, [64.0], atol=0.01)
    assert not correct.ambiguous.any()


@pytest.mark.parametrize("sigma", [2.0, 5.0, 12.0, 20.0])
def test_inverse_resampling(sigma):
    """Preserve the location of an isolated pulse across normalized window boundaries."""
    axis = np.arange(512)
    center = 16 * sigma / 5 + 32 * sigma / 5
    signal = np.exp(-0.5 * ((axis - center) / sigma) ** 2)
    detector = dp.detectors.NeuralDeconvolution(kernel=dp.kernels.Gaussian(sigma=sigma))
    events = detector.detect(signal)
    np.testing.assert_allclose(events.positions, [center], atol=0.01)
    np.testing.assert_allclose(events.heights, [1.0], atol=0.01)

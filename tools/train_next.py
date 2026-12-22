"""Train compact six-channel candidates on fresh synthetic batches."""

import argparse
from pathlib import Path
import json
import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d
import tensorflow as tf
from tensorflow import keras
from DeepPeak import SignalCharacterizer
from DeepPeak.multitask import decode


def simulate(*, rng, count, difficulty=1.0, kernel=None):
    """Draw independent 128-sample traces and dense parameter targets.

    Parameters
    ----------
    rng : numpy.random.Generator
        Persistent random stream for one split.
    count : int
        Number of traces in this batch.
    difficulty : float
        Curriculum progress from zero to one.
    kernel : ndarray, optional
        Measured unit-height profile centered at its middle sample, resampled
        to a nominal Gaussian-equivalent width of five samples.

    Returns
    -------
    signals, labels : ndarray
        Shapes (count, 128, 1) and (count, 128, 7). The extra target identifies
        the pulse family. Width is a scale in samples, height is dimensionless.
    """
    if count < 1 or not 0 <= difficulty <= 1:
        raise ValueError("Invalid batch size or difficulty.")
    x = np.arange(128, dtype=np.float32)
    gaps = rng.integers(round(19 - 16 * difficulty), 26, (count, 3))
    centers = np.pad(gaps.cumsum(axis=1), ((0, 0), (1, 0)))
    centers += rng.integers(8, 120 - centers[:, -1])[:, None]
    offset = rng.uniform(-0.5, 0.5, centers.shape)
    width = rng.uniform(2.5, 7, centers.shape)
    height = rng.uniform(0.35, 1.45, centers.shape)
    height[rng.random(centers.shape) < 0.23] = 0
    height[rng.random(count) < 0.05] = 0
    family = rng.integers(1, 4 if kernel is not None else 3, (count, 1, 1))
    family[rng.random(count) > 0.55 * difficulty] = 0
    z = ((x - (centers + offset)[..., None]) / width[..., None]).astype("float32")
    shape = np.exp(-0.5 * z * z)
    lorentz = family[:, 0, 0] == 1
    shape[lorentz] = 1 / (1 + z[lorentz] ** 2)
    skew = family[:, 0, 0] == 2
    shape[skew] = np.exp(-0.5 * (z[skew] / np.where(z[skew] < 0, 0.65, 1.65)) ** 2)
    if kernel is not None:
        measured = family[:, 0, 0] == 3
        shape[measured] = np.interp(z[measured] * 5, np.arange(len(kernel)) - len(kernel) // 2, kernel, left=0, right=0)
    pulses = (height[..., None] * shape).sum(axis=1)
    baseline = rng.uniform(-0.2, 0.2, (count, 1)) + rng.uniform(-0.3, 0.3, (count, 1)) * x / 128
    signal = pulses.copy()
    photon = rng.random(count) < 0.2 * difficulty
    signal[photon] = (rng.poisson(np.maximum(0, 40 * pulses[photon] + 2)) - 2) / 40
    noise = rng.normal(size=signal.shape)
    colored = rng.random(count) < 0.3 * difficulty
    noise[colored] += 1.6 * gaussian_filter1d(noise[colored], 2, axis=1)
    signal += baseline + noise * rng.uniform(0.01, 0.05 + 0.17 * difficulty, (count, 1))
    step = rng.choice([0.001, 0.005, 0.02], (count, 1))
    signal = np.round(signal / step) * step
    labels = np.zeros((count, 128, 7), np.float32)
    labels[np.arange(count)[:, None], centers, :4] = np.stack([height > 0, offset, height, width], axis=-1)
    labels[..., 4] = baseline
    labels[..., 5] = baseline + pulses
    labels[..., 6] = family[:, :, 0]
    return signal[..., None].astype("float32"), labels


def pulse_loss(target, raw):
    """Fit event parameters and the clean analytic waveform at labelled centers."""
    mask, shift, amplitude, sigma, background, clean, family = tf.unstack(target, axis=-1)
    score, offset, height, width, baseline, scale = decode(raw=raw)
    location = tf.nn.weighted_cross_entropy_with_logits(labels=mask, logits=raw[..., 0], pos_weight=12.0)
    residual = height - amplitude
    parameters = (offset - shift) ** 2 + (width - sigma) ** 2 / 16 + residual**2 + 0.03 * (tf.math.log(scale) + 0.5 * (residual / scale) ** 2)
    centers = tf.math.top_k(mask, k=4).indices
    selected = tf.gather(tf.stack([offset, width, height * mask], axis=-1), centers, batch_dims=1)
    delta, spread, peak = tf.unstack(selected[..., None, :], axis=-1)
    distance = (tf.range(128, dtype=tf.float32) - tf.cast(centers[..., None], tf.float32) - delta) / spread
    kind = family[:, :1, None]
    scaled = tf.where((kind == 2) & (distance < 0), distance / 0.65, tf.where(kind == 2, distance / 1.65, distance))
    response = tf.where(kind == 1, 1 / (1 + distance**2), tf.exp(-0.5 * scaled**2))
    waveform = baseline + tf.reduce_sum(peak * response, axis=1)
    # Empirical pulse shapes have no analytic forward model.
    reconstruction = tf.where(family == 3, 0.0, (waveform - clean) ** 2)
    return tf.reduce_mean(location + (baseline - background) ** 2 + reconstruction) + tf.reduce_sum(mask * parameters) / tf.maximum(1.0, tf.reduce_sum(mask))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--profile", type=Path)
    parser.add_argument("--count", type=int, default=1_000_000)
    parser.add_argument("--filters", type=int, nargs="+", default=[8, 16])
    args = parser.parse_args()
    if args.count < 256 or min(args.filters) < 1:
        parser.error("Choose at least 256 traces and positive channel counts.")
    args.output.mkdir(exist_ok=False, parents=True)
    kernel = None
    if args.profile:
        frame = pd.read_csv(args.profile, skiprows=[1], nrows=500000)
        if len(frame) < 2 or not np.allclose(np.diff(frame["Time"]) * 1e-3, 8e-9, rtol=0.002, atol=0):
            parser.error("Expected a 125 MHz recording with Time in milliseconds.")
        signal = frame["Channel A"].to_numpy()
        profile = SignalCharacterizer.from_trace(signal=signal, sampling_rate=125e6, half_window=180, prominence=0.035, acquisition=args.profile.name)
        kernel = np.interp(np.arange(-30, 31) * 6, np.arange(-180, 181), profile.kernel)
        np.save(args.output / "kernel.npy", kernel)
    for filters in args.filters:
        keras.utils.set_random_seed(7401)
        rng = np.random.default_rng(7401)
        inputs = keras.Input((None, 1))
        hidden = keras.layers.Conv1D(filters, 9, padding="same", activation="swish")(inputs)
        for size in (5, 9, 13, 5):
            block = keras.layers.Conv1D(filters, size, padding="same", activation="swish")(hidden)
            hidden = keras.layers.Add()([hidden, block])
        outputs = keras.layers.Conv1D(6, 1, bias_initializer=keras.initializers.Constant([-4.0, 0.0, 0.0, 0.0, 0.0, -2.0]))(hidden)
        model = keras.Model(inputs, outputs)
        model.compile(optimizer=keras.optimizers.Adam(0.003, clipnorm=1.0), loss=pulse_loss)
        for start in range(0, args.count, 256):
            progress = start / args.count
            model.optimizer.learning_rate.assign(0.0003 + 0.0027 * (1 - progress) ** 0.7)
            signals, labels = simulate(rng=rng, count=min(256, args.count - start), difficulty=min(1.0, progress * 2.5), kernel=kernel)
            loss = model.train_on_batch(signals, labels)
            if not np.isfinite(loss):
                raise ValueError("Nonfinite training loss")
            if start % 25600 == 0 or start + 256 >= args.count:
                print(filters, min(start + 256, args.count), loss, flush=True)
                model.reset_metrics()
        keras.Model(inputs, outputs).save(args.output / f"candidate-{filters}.keras")
    manifest = dict(filters=args.filters, count=args.count, seed=7401, profile=args.profile.name if args.profile else None, tensorflow=tf.__version__, numpy=np.__version__)
    (args.output / "training.json").write_text(json.dumps(manifest, indent=2) + "\n")

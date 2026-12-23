"""Reproducible waveform benchmark training primitives. TensorFlow is training-only."""

from pathlib import Path
import numpy as np
import tensorflow as tf
from train_waveform import quantize

ROOT = Path(__file__).resolve().parents[1]
DILATIONS = (1, 2, 4, 5, 2, 1)


def examples(*, rng, count, ratio, stress=False, template=None, native=False, calibrated=False):
    """Draw independent windows, truth and training-only event labels."""
    width = rng.uniform(3, 12) if stress and not native else rng.uniform(4, 6)
    size = 128 if stress else 88
    number = rng.choice([0, 1, 2, 3], count, p=[0.08, 0.27, 0.54, 0.11])
    if stress:
        number[: count // 3] = rng.integers(4, 11, count // 3)
    slots = 10 if stress else 3
    gaps = rng.uniform(1 if stress else 3.2, 10 if stress else 17, (count, slots))
    gaps[:, 0] = 0
    positions = np.cumsum(gaps, axis=1)
    positions += (
        rng.uniform(-5, 5, (count, 1)) + size / 2 - positions[np.arange(count), np.maximum(0, number - 1), None] / 2
    )
    heights = rng.uniform(0.05 if stress else 0.35, 2 if stress else 1.33, positions.shape)
    valid = np.arange(slots) < number[:, None]
    heights *= valid
    distance = np.arange(size)[None, :, None] - positions[:, None, :]
    spread = width * rng.uniform(0.90 if stress else 0.99, 1.10 if stress else 1.01, (count, 1, 1))
    if calibrated:
        spread = width
    response = np.exp(-0.5 * (distance / spread) ** 2)
    if stress:
        # Broad singles and asymmetric tails compete with real doublets.
        response[: count // 2] = np.exp(
            -0.5
            * (distance[: count // 2] / spread[: count // 2] / np.where(distance[: count // 2] > 0, 1.25, 1.0)) ** 2
        )
        if template is not None:
            response[count // 2 :] = np.interp(
                distance[count // 2 :] * 5 / spread[count // 2 :],
                np.arange(len(template)) - template.argmax(),
                template,
                left=0,
                right=0,
            )
    clean = (response * heights[:, None, :]).sum(2)
    target = (heights[:, None, :] * np.exp(-0.5 * (distance / (ratio * width)) ** 2)).sum(2)
    noise = rng.normal(size=clean.shape)
    if stress:
        noise[:, 1:] += 0.55 * noise[:, :-1]
        noise += rng.uniform(-1, 1, (count, 1)) * np.linspace(-1, 1, size)
        noise += rng.uniform(0, 1, (count, 1)) * np.sin(np.arange(size) * 0.25 + rng.uniform(0, 6.28, (count, 1)))
    noisy = (
        clean
        + noise * rng.uniform(0.003, 0.075 if stress else 0.055, (count, 1))
        + rng.uniform(-0.015, 0.015, (count, 1))
    )
    if calibrated:
        noisy = clean + rng.normal(0, 0.035, clean.shape)
    if stress:
        noisy = np.clip(noisy, -0.5, rng.uniform(1.7, 5, (count, 1)))
    near = (abs(distance) <= 0.5) & valid[:, None, :]
    labels = np.stack(
        [
            near.any(2),
            (near * heights[:, None, :]).sum(2),
            -(near * distance).sum(2),
            (((abs(distance) < width) & valid[:, None, :]).sum(2) > 1),
        ],
        2,
    )
    return tuple(tf.constant(a[..., None], tf.float32) for a in (noisy, target, clean)) + (
        tf.constant(labels, tf.float32),
        tf.constant(width, tf.float32),
    )


def forward_kernel(*, width, ratio):
    """Sample the symmetric incremental Gaussian blur, including gain."""
    grid = tf.range(-24.0, 25.0)
    kernel = tf.exp(-0.5 * (grid / (width * tf.sqrt(1.0 - ratio**2))) ** 2)
    return kernel[:, None, None] / (ratio * tf.reduce_sum(kernel))


def integer_network(*, data, width, params):
    """Run the same six quantized convolutions used by the streaming core."""
    values = quantize(values=data, scale=4096.0, limit=32768.0)
    for i, dilation in enumerate(DILATIONS):
        weights = quantize(values=params[f"w{i}"], scale=64.0, limit=128.0)
        bias = quantize(values=params[f"b{i}"] + (width - 5) * params[f"s{i}"], scale=262144.0, limit=2097152.0)
        values = tf.nn.convolution(values, weights, padding="SAME", dilations=[dilation]) + bias
        values = quantize(values=tf.nn.relu(values), scale=4096.0, limit=32768.0)
        if i == 4:
            features = values
    return values, features


def init_network(*, name):
    """Initialize from a frozen Q6/Q18 network without modifying its archive."""
    with np.load(ROOT / f"DeepPeak/weights/{name}.npz") as arrays:
        return {
            key: tf.Variable(value / (64 if key.startswith("w") else 262144), dtype=tf.float32)
            for key, value in arrays.items()
        }


def teacher_layers(*, channels=64):
    """Build four independent residual correction stages and a multitask head."""
    stages = []
    for _ in range(4):
        stages.append(
            tf.keras.Sequential(
                [
                    tf.keras.layers.Input((None, 5)),
                    tf.keras.layers.Conv1D(channels, 5, padding="same", activation="relu"),
                    *[
                        tf.keras.layers.Conv1D(channels, 5, padding="same", dilation_rate=d, activation="relu")
                        for d in (1, 2, 4)
                    ],
                    tf.keras.layers.Conv1D(1, 3, padding="same", kernel_initializer="zeros"),
                ]
            )
        )
    return stages


def unfold(*, signal, width, start, stages, kernel):
    """Take four fixed gradient steps with independent learned corrections."""
    estimate = start
    predictions = []
    for stage in stages:
        residual = signal - tf.nn.conv1d(estimate, kernel, 1, "SAME")
        gradient = tf.nn.conv1d(residual, kernel, 1, "SAME")
        correction = stage(
            tf.concat([signal, estimate, residual, gradient * 0.2, tf.ones_like(signal) * (width - 5)], axis=-1)
        )
        estimate = tf.nn.relu(estimate + 0.025 * gradient + correction)
        predictions.append(estimate)
    return predictions


def objective(*, prediction, target, clean, kernel, labels, auxiliary, mode):
    """Evaluate target, transport, valley, negative and multitask objectives."""
    residual = prediction - target
    peaks = tf.cast((target == tf.nn.max_pool1d(target, 5, 1, "SAME")) & (target > 0.1), tf.float32)
    timing = tf.reduce_mean((residual[:, 1:] - residual[:, :-1]) ** 2)
    forward = tf.nn.conv1d(prediction, kernel, 1, "SAME")
    consistency = tf.reduce_mean((forward[:, 20:-20] - clean[:, 20:-20]) ** 2)
    loss = tf.reduce_mean(residual**2 * (1 + 1.5 * peaks)) + 0.5 * timing + 0.45 * consistency
    if mode == "base":
        return loss
    # Unit-mass 1D transport for nonblank examples. Floor tiny predictions
    # to avoid division by vanishing mass at initialization.
    cumulative = tf.cumsum(tf.concat([prediction, target], axis=-1), axis=1)
    cumulative /= tf.maximum(cumulative[:, -1:], 0.1)
    transport = tf.reduce_mean(
        tf.abs(cumulative[:, :, 0] - cumulative[:, :, 1]) * tf.cast(tf.reduce_max(target, axis=1) > 0.05, tf.float32)
    )
    valley = tf.cast((-target == tf.nn.max_pool1d(-target, 3, 1, "SAME")) & (labels[:, :, 3:] > 0.5), tf.float32)
    delta = tf.minimum(abs(residual), 0.15)
    huber = delta * (abs(residual) - 0.5 * delta)
    relative = peaks * residual**2 / (0.3 + target) ** 2
    loss += 0.02 * transport + tf.reduce_mean(
        0.45 * huber
        + 0.3 * relative
        + valley * residual**2
        + 0.25 * tf.cast(target < 0.005, tf.float32) * prediction**2
    )
    if mode == "shape":
        return loss
    center, height, offset, multi = tf.unstack(labels, axis=2)
    if mode in ("readout", "height"):
        # Penalize the height actually read out near each true arrival.
        left = prediction[:, :-2, 0]
        middle = prediction[:, 1:-1, 0]
        right = prediction[:, 2:, 0]
        curvature = tf.maximum((middle - left) + (middle - right), 1e-4)
        fraction = tf.clip_by_value((right - left) / curvature, -1.0, 1.0)
        refined = middle + 0.125 * fraction * (right - left)
        maximum = tf.nn.max_pool1d(refined[..., None], 3, 1, "SAME")[:, :, 0]
        relative = (maximum - height[:, 1:-1]) / (height[:, 1:-1] + 0.15)
        penalty = 0.04 * tf.math.log1p((relative / 0.2) ** 2)
        loss += (6.0 if mode == "height" else 1.4) * tf.reduce_mean(penalty * center[:, 1:-1])
    logits, amplitude, position, count, error = tf.unstack(auxiliary, axis=2)
    local = tf.nn.weighted_cross_entropy_with_logits(labels=center, logits=logits, pos_weight=8.0)
    ambiguity = tf.nn.sigmoid_cross_entropy_with_logits(labels=multi, logits=count)
    difference = tf.stop_gradient(abs(residual[:, :, 0])) - tf.nn.softplus(error)
    return loss + tf.reduce_mean(
        0.0005 * local
        + 0.0004 * ambiguity
        + 0.008 * center * ((height - amplitude) ** 2 + (offset - position) ** 2)
        + 0.002 * tf.maximum(0.9 * difference, -0.1 * difference)
    )

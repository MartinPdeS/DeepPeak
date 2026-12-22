"""Train a two-step convolutional inverse for continuous fixed-point inference."""

import argparse
from pathlib import Path
import numpy as np
import tensorflow as tf


def batch(*, rng, count):
    """Draw 64 coarse samples with random pulse phase, width, gain and overlap."""
    axis = np.arange(64, dtype=np.float32)
    center = rng.uniform(21, 43, (count, 1))
    spacing = rng.uniform(3, 16, (count, 1))
    number = rng.choice([0, 1, 2], (count, 1), p=[0.12, 0.36, 0.52])
    centers = center + spacing * np.where(number == 2, [-0.5, 0.5], [0.0, 0.0])
    heights = rng.uniform(0.36, 1.42, (count, 2)) * (np.arange(2) < number)
    widths = rng.uniform(3.5, 5.7, (count, 1)) * rng.uniform(0.97, 1.03, (count, 2))
    distance = centers[:, :, None] - axis
    pulses = heights[:, :, None] * np.exp(-0.5 * (distance / widths[:, :, None]) ** 2)
    baseline = rng.uniform(-0.06, 0.06, (count, 1)) + rng.uniform(-0.08, 0.08, (count, 1)) * (axis / 64 - 0.5)
    signal = baseline + pulses.sum(axis=1) + rng.normal(size=baseline.shape) * rng.uniform(0.002, 0.026, (count, 1))
    closest = np.argmin(abs(distance) + 100 * (heights[:, :, None] == 0), axis=1)
    rows = np.arange(count)[:, None]
    offset = distance[rows, closest, axis.astype(int)]
    height = heights[rows, closest]
    target = np.stack([(height > 0) * np.exp(-0.5 * (offset / 0.58) ** 2), height, np.clip(offset, -1, 1), widths[rows, closest] / 4], axis=-1)
    return signal[..., None].astype("float32"), target.astype("float32")


def quantize(*, values, scale, minimum, maximum):
    """Use round-to-nearest with positive ties, saturation and straight-through gradients."""
    bounded = tf.clip_by_value(values, minimum / scale, maximum / scale)
    return bounded + tf.stop_gradient(tf.floor(bounded * scale + 0.5) / scale - bounded)


class StreamNetwork(tf.Module):
    """Five parallel regression outputs with two learned impulse updates."""

    def __init__(self):
        super().__init__()
        self.layers = []
        for taps, inputs, outputs in [(7, 1, 1), (5, 1, 1), (3, 3, 12), (3, 12, 12), (1, 12, 5)]:
            weights = tf.keras.initializers.GlorotUniform()(shape=(taps, inputs, outputs))
            self.layers.append((tf.Variable(weights), tf.Variable(tf.zeros(outputs))))
        self.layers[0][0].assign(np.array([-0.45, -0.08, 0.25, 0.69, 0.25, -0.08, -0.45]).reshape(7, 1, 1))
        self.layers[-1][1].assign([-3.0, 0.6, 0.0, 1.0, 0.15])
        self.response = tf.constant(np.round(64 * np.exp(-0.5 * (np.arange(-5, 6) / 4) ** 2)) / 64, tf.float32)[:, None, None]

    def apply_layer(self, *, values, index, skip=0.0):
        """Apply one trainable filter bank including quantized accumulator bias."""
        weight, bias = self.layers[index]
        output = tf.nn.conv1d(values, quantize(values=weight, scale=64.0, minimum=-128.0, maximum=127.0), stride=1, padding="SAME")
        output += quantize(values=bias, scale=262144.0, minimum=-2097152.0, maximum=2097151.0) + skip
        return quantize(values=output, scale=4096.0, minimum=-32768.0 if index == 4 else 0.0, maximum=32767.0)

    def __call__(self, signal):
        """Predict logits, heights, offsets, relative sigma and absolute height errors."""
        signal = quantize(values=signal, scale=4096.0, minimum=-32768.0, maximum=32767.0)
        first = self.apply_layer(values=signal, index=0)
        residual = signal - tf.nn.conv1d(first, self.response, 1, "SAME")
        residual = quantize(values=residual, scale=4096.0, minimum=-32768.0, maximum=32767.0)
        second = self.apply_layer(values=residual, index=1, skip=first)
        hidden = self.apply_layer(values=tf.concat([signal, first, second], axis=-1), index=2)
        hidden = self.apply_layer(values=hidden, index=3)
        return self.apply_layer(values=hidden, index=4)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=12000)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.steps < 1:
        parser.error("--steps must be positive")
    tf.keras.utils.set_random_seed(1819)
    rng = np.random.default_rng(1819)
    network = StreamNetwork()
    optimizer = tf.keras.optimizers.Adam(tf.keras.optimizers.schedules.CosineDecay(0.004, args.steps, alpha=0.06), clipnorm=1.0)

    @tf.function
    def train_step(signal, target):
        """Supervise valid central samples so padding never identifies a pulse."""
        with tf.GradientTape() as tape:
            logits, amplitude, offset, width, error = tf.unstack(network(signal)[:, 12:-12], axis=-1)
            mask, truth, shift, spread = tf.unstack(target[:, 12:-12], axis=-1)
            classification = tf.nn.sigmoid_cross_entropy_with_logits(labels=mask, logits=logits)
            residual = amplitude - truth
            regression = 2 * residual**2 + 0.35 * (offset - shift) ** 2 + (width - spread) ** 2 + 0.5 * (error - tf.stop_gradient(abs(residual))) ** 2
            loss = 10 * tf.reduce_mean(classification) + tf.reduce_sum(mask * regression) / tf.maximum(1.0, tf.reduce_sum(mask))
        optimizer.apply_gradients(zip(tape.gradient(loss, network.trainable_variables), network.trainable_variables))
        return loss

    for step in range(1, args.steps + 1):
        loss = train_step(*batch(rng=rng, count=128))
        if step == 1 or step % 500 == 0 or step == args.steps:
            print(step, float(loss), flush=True)
    params = {}
    for i, (weights, bias) in enumerate(network.layers):
        params[f"w{i}"] = np.clip(np.floor(weights.numpy() * 64 + 0.5), -128, 127).astype(np.int8)
        params[f"b{i}"] = np.clip(np.floor(bias.numpy() * 262144 + 0.5), -2097152, 2097151).astype(np.int32)
    np.savez_compressed(args.output, **params)

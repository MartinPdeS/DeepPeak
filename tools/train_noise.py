"""Fit noise-dependent bias corrections without changing the nominal network."""

import argparse
from pathlib import Path
from DeepPeak.fpga import V2_RATIO
import numpy as np
import tensorflow as tf
from train_waveform import quantize


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--v2", action="store_true", help="Train against the V2 archive and target only")
    args = parser.parse_args()
    ratio = V2_RATIO if args.v2 else 0.3
    archive = ("v2-" if args.v2 else "") + "noise.npz"
    rng = np.random.default_rng(942219)
    root = Path(__file__).resolve().parents[1] / "DeepPeak/weights"
    corrections = {}
    for model in ("v2",) if args.v2 else ("tiny", "standard", "xl"):
        tensors = dict(np.load(root / f"{model}.npz"))
        offsets = [tf.Variable(tf.zeros(tensors[f"b{i}"].shape)) for i in range(6)]
        optimizer = tf.keras.optimizers.Adam(tf.keras.optimizers.schedules.CosineDecay(0.0006, 3000))

        @tf.function
        def step(signal, target, width, noise):
            """Fit only bias slopes around the original reference noise level."""
            with tf.GradientTape() as tape:
                output = quantize(values=signal, scale=4096.0, limit=32768.0)
                for i, dilation in enumerate((1, 2, 4, 5, 2, 1)):
                    kernel = tf.constant(tensors[f"w{i}"], tf.float32) / 64.0
                    bias = tf.constant(tensors[f"b{i}"], tf.float32) + (width - 5) * tf.constant(
                        tensors[f"s{i}"], tf.float32
                    )
                    bias = quantize(
                        values=bias / 262144.0 + offsets[i] * ((noise - 0.035) / 0.035), scale=262144.0, limit=2097152.0
                    )
                    output = tf.nn.convolution(output, kernel, padding="SAME", dilations=[dilation]) + bias
                    output = quantize(values=tf.nn.relu(output), scale=4096.0, limit=32768.0)
                loss = tf.reduce_mean((target - output) ** 2 * (1 + target))
            optimizer.apply_gradients(zip(tape.gradient(loss, offsets), offsets))
            return loss

        for iteration in range(3000):
            count = 48
            noise = rng.uniform(0.002, 0.07)
            width = rng.uniform(4.0, 6.0)
            number = rng.choice(4, (count, 1), p=[0.1, 0.3, 0.5, 0.1])
            positions = np.cumsum(rng.uniform(3.5, 16, (count, 3)), axis=1) + 18
            heights = rng.uniform(0.36, 1.32, (count, 3)) * (np.arange(3) < number)
            distance = np.arange(88)[None, :, None] - positions[:, None, :]
            signals = (np.exp(-0.5 * (distance / width) ** 2) * heights[:, None, :]).sum(2)
            target = (np.exp(-0.5 * (distance / (ratio * width)) ** 2) * heights[:, None, :]).sum(2)
            signals += rng.normal(0, noise, signals.shape)
            loss = step(
                signals[:, :, None].astype("float32"),
                target[:, :, None].astype("float32"),
                tf.constant(width, tf.float32),
                tf.constant(noise, tf.float32),
            )
        print(model, float(loss), flush=True)
        for i, offset in enumerate(offsets):
            corrections[f"{model}{i}"] = np.rint(offset.numpy() * 262144).astype(np.int32)
        np.savez_compressed(root / archive, **corrections)

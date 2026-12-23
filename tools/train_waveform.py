"""Train a sample-rate, fixed-point waveform deconvolver on synthetic pulses."""

import argparse
from pathlib import Path
import numpy as np
import tensorflow as tf


def batch(*, rng, count, width=5.0, hard=False, template=None):
    """Return noisy, sharpened and clean traces with shape (count, 80, 1)."""
    number = rng.choice(4, (count, 1), p=[0.08, 0.32, 0.49, 0.11])
    gaps = rng.uniform(3.5 if hard else 4, 10 if hard else 19, (count, 2))
    positions = np.cumsum(np.column_stack([np.zeros(count), gaps]), axis=1)
    positions += (
        rng.uniform(31, 49, (count, 1)) - positions[np.arange(count), np.maximum(0, number[:, 0] - 1), None] / 2
    )
    heights = (rng.uniform(0.36, 1.32, (count, 3)) * (np.arange(3) < number))[:, :, None]
    distance = np.arange(80) - positions[:, :, None]
    sigma = rng.uniform(width - 0.1, width + 0.1, (count, 1, 1))
    clean = (heights * np.exp(-0.5 * (distance / sigma) ** 2)).sum(1)
    if template is not None:
        clean = (
            heights
            * np.interp(distance * (5 / sigma), np.arange(len(template)) - template.argmax(), template, left=0, right=0)
        ).sum(1)
    target = (heights * np.exp(-0.5 * (distance / (0.3 * width)) ** 2)).sum(1)
    noisy = (
        clean
        + rng.normal(size=clean.shape) * rng.uniform(0.002, 0.06, (count, 1))
        + rng.uniform(-0.02, 0.02, (count, 1))
    )
    return tuple(values[..., None].astype("float32") for values in (noisy, target, clean))


def quantize(*, values, scale, limit):
    """Round half upward with straight-through gradients inside saturation limits."""
    bounded = tf.clip_by_value(values, -limit / scale, (limit - 1) / scale)
    return bounded + tf.stop_gradient(tf.floor(bounded * scale + 0.5) / scale - bounded)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=12000)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--channels", type=int, choices=[5, 10, 16], default=10)
    parser.add_argument("--conditioned", action="store_true", help="Learn width-dependent biases over sigma 4 to 6")
    parser.add_argument("--teacher", type=Path, help="Distill a conditioned model into fewer channels")
    parser.add_argument("--residual", action="store_true", help="Fold identity paths into the middle convolution taps")
    parser.add_argument(
        "--mine", action="store_true", help="Increase the loss on the hardest quartile within each batch"
    )
    parser.add_argument("--seed", type=int, default=7341)
    parser.add_argument("--response", type=Path, help="Positive peak-centered reference .npy at sigma five samples")
    args = parser.parse_args()
    if args.steps < 1:
        parser.error("steps must be positive")
    tf.keras.utils.set_random_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    channels = args.channels
    specs = [
        (13, 1, channels, 1),
        (5, channels, channels, 2),
        (3, channels, channels, 4),
        (3, channels, channels, 5),
        (3, channels, channels, 2),
        (5, channels, 1, 1),
    ]
    template = None
    if args.response:
        template = np.load(args.response)
        if template.ndim != 1 or len(template) < 5 or not np.isfinite(template).all() or template.max() <= 0:
            parser.error("Provide a finite isolated response in a one-dimensional array.")
        template = template / template.max()
    params = []
    shortcuts = []
    slopes = []
    if args.conditioned and channels == 10:
        initial = dict(np.load(Path(__file__).resolve().parents[1] / "DeepPeak/weights/waveform.npz"))
    else:
        initial = None
    if args.teacher and not args.conditioned:
        parser.error("teacher requires conditioned training")
    teacher = dict(np.load(args.teacher)) if args.teacher else None
    for i, (taps, inputs, outputs, dilation) in enumerate(specs):
        shortcut = np.zeros((taps, inputs, outputs), dtype="float32")
        if args.residual and inputs == outputs:
            shortcut[taps // 2] = np.eye(inputs)
        shortcuts.append(shortcut)
        if initial:
            params.extend(
                [
                    tf.Variable(initial[f"w{i}"] / 64 - shortcut, dtype=tf.float32),
                    tf.Variable(initial[f"b{i}"] / 262144, dtype=tf.float32),
                ]
            )
        else:
            params.extend(
                [
                    tf.Variable(tf.keras.initializers.GlorotUniform()((taps, inputs, outputs))),
                    tf.Variable(tf.fill([outputs], 0.1 if outputs == 1 else 0.0)),
                ]
            )
        if args.conditioned:
            slopes.append(tf.Variable(tf.zeros(outputs)))
    variables = params + slopes
    optimizer = tf.keras.optimizers.Adam(
        tf.keras.optimizers.schedules.CosineDecay(0.001 if initial else 0.003, args.steps, alpha=0.025), clipnorm=0.5
    )

    @tf.function
    def train_step(noisy, target, clean, width):
        """Train on waveform, peak height, timing gradient and forward consistency."""
        delta = width - 5.0
        blur = width * tf.sqrt(0.91)
        response = tf.exp(-0.5 * (tf.range(-20.0, 21.0) / blur) ** 2)
        response = response[:, None, None] / (0.3 * tf.reduce_sum(response))
        if teacher:
            prediction = quantize(values=noisy, scale=4096.0, limit=32768.0)
            for i, (_, _, _, dilation) in enumerate(specs):
                kernel = tf.constant(teacher[f"w{i}"], tf.float32) / 64.0
                offset = tf.constant(teacher[f"b{i}"], tf.float32) + delta * tf.constant(teacher[f"s{i}"], tf.float32)
                prediction = (
                    tf.nn.convolution(prediction, kernel, padding="SAME", dilations=[dilation])
                    + tf.floor(offset + 0.5) / 262144
                )
                prediction = quantize(values=tf.nn.relu(prediction), scale=4096.0, limit=32768.0)
        with tf.GradientTape() as tape:
            values = quantize(values=noisy, scale=4096.0, limit=32768.0)
            for i, (_, _, _, dilation) in enumerate(specs):
                weight = quantize(values=params[2 * i] + shortcuts[i], scale=64.0, limit=128.0)
                bias = quantize(
                    values=params[2 * i + 1] + (slopes[i] * delta if slopes else 0.0), scale=262144.0, limit=2097152.0
                )
                values = tf.nn.convolution(values, weight, padding="SAME", dilations=[dilation]) + bias
                values = quantize(values=tf.nn.relu(values), scale=4096.0, limit=32768.0)
            residual = values - target
            peak_mask = tf.cast(target == tf.nn.max_pool1d(target, 5, 1, "SAME"), tf.float32) * tf.cast(
                target > 0.1, tf.float32
            )
            waveform = tf.reduce_mean(residual**2)
            height = tf.reduce_mean(peak_mask * residual**2)
            timing = tf.reduce_mean((residual[:, 1:] - residual[:, :-1]) ** 2)
            reconvolved = tf.nn.conv1d(values, response, 1, "SAME")
            consistency = tf.reduce_mean((reconvolved[:, 20:-20] - clean[:, 20:-20]) ** 2)
            loss = waveform + 1.5 * height + 0.5 * timing + 0.45 * consistency
            if template is not None:
                # A Gaussian forward check would reward the wrong response.
                loss -= 0.45 * consistency
            if args.mine:
                hardest = tf.math.top_k(tf.reduce_mean(residual**2, axis=[1, 2]), k=16).values
                loss += 0.15 * tf.reduce_mean(hardest)
            if teacher:
                loss += 0.4 * tf.reduce_mean((prediction - values) ** 2)
        optimizer.apply_gradients(zip(tape.gradient(loss, variables), variables))
        return loss, waveform, consistency

    for step in range(1, args.steps + 1):
        width = rng.uniform(4, 6) if args.conditioned else 5.0
        losses = train_step(
            *batch(rng=rng, count=64, width=width, template=template, hard=args.conditioned and step % 3 == 0),
            tf.constant(width, tf.float32),
        )
        if step == 1 or step % 500 == 0 or step == args.steps:
            print(step, *map(float, losses), flush=True)
            arrays = {}
            for i in range(len(specs)):
                arrays[f"w{i}"] = np.clip(
                    np.floor((params[2 * i].numpy() + shortcuts[i]) * 64 + 0.5), -128, 127
                ).astype(np.int8)
                arrays[f"b{i}"] = np.clip(np.floor(params[2 * i + 1].numpy() * 262144 + 0.5), -2097152, 2097151).astype(
                    np.int32
                )
                if slopes:
                    arrays[f"s{i}"] = np.rint(slopes[i].numpy() * 262144).astype(np.int32)
            np.savez_compressed(args.output, **arrays)

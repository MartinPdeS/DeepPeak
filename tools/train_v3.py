"""Train fixed-latency multi-output waveform networks from synthetic signals."""

import argparse
from pathlib import Path
import numpy as np
import tensorflow as tf
from train_waveform import quantize
from v2_training import ROOT, DILATIONS

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--profile", choices=["nano", "standard", "precision"], required=True)
parser.add_argument("--steps", type=int, default=8000)
parser.add_argument("--response", type=Path, help="Optional isolated response .npy sampled at sigma five")
parser.add_argument("--band", choices=["native", "narrow", "wide"], default="native", help="Train native first, then fine-tune each outer band.")
args = parser.parse_args()
outer = args.band != "native"
suffix = "-" + args.band if outer else ""
rng = np.random.default_rng(72631)
tf.keras.utils.set_random_seed(72631)
template = None if args.response is None else np.load(args.response, allow_pickle=False)
if template is not None:
    if template.ndim != 1 or not np.isfinite(template).all() or template.max() <= 0:
        raise ValueError("Provide a finite positive pulse.")
    template = template / template.max()
directory = ROOT / "DeepPeak/weights"
source = {"standard": "tiny", "precision": "v2"}.get(args.profile)
dilations = DILATIONS if source else (1, 2, 4, 1)
variables = {}
archive = np.load(directory / f"{source}.npz") if source else None
for i in range(len(dilations)):
    if source:
        weight = archive[f"w{i}"] / 64
        bias = archive[f"b{i}"] / 262144
        slope = archive[f"s{i}"] / 262144
        if i == 5:
            weight = weight * [1, 0.85, 1, 1, 0.1]
            bias = bias * [1, 0.85, 1, 1, 0.1] + [0, 0, 0.03, 0.03, 0.06]
            slope = slope * [1, 0.85, 1, 1, 0.1]
    else:
        shape = [(7, 1, 3), (3, 3, 3), (3, 3, 3), (3, 3, 5)][i]
        weight = rng.normal(0, 0.3, shape)
        bias = np.full(shape[-1], 0.1)
        slope = np.zeros_like(bias)
    for key, value in dict(w=weight, b=bias, s=slope, n=bias * 0, g=bias * 0, h=bias * 0).items():
        variables[f"{key}{i}"] = tf.Variable(value, dtype=tf.float32)
if outer:
    with np.load(directory / f"v3-{args.profile}.npz") as base:
        for key, value in variables.items():
            value.assign(base[key])
    if args.band == "wide":
        dilations = (1, 4, 8, 2) if not source else (1, 4, 8, 10, 4, 1)
masks = {}
optimizer = tf.keras.optimizers.Adam(tf.keras.optimizers.schedules.CosineDecay(0.001 if source else 0.004, args.steps, alpha=0.03), clipnorm=0.3)


@tf.function
def train(*, signal, target, width, noise, mask, refining):
    """Update all output channels through folded, quantized convolutions."""
    with tf.GradientTape() as tape:
        x = signal
        for i, dilation in enumerate(dilations):
            gain = 1 + variables[f"g{i}"] * width + variables[f"h{i}"] * noise
            weight = quantize(values=variables[f"w{i}"] * gain * masks[i], scale=64, limit=128)
            bias = variables[f"b{i}"] + variables[f"s{i}"] * width + variables[f"n{i}"] * noise
            values = tf.nn.convolution(x, weight, padding="SAME", dilations=[dilation]) + quantize(values=bias, scale=262144, limit=2097152)
            x = quantize(values=tf.nn.relu(values), scale=4096, limit=32768)
        residual = x[:, :, :3] - target[:, :, :3]
        difference = tf.stop_gradient(abs(residual[:, :, 0])) - x[:, :, 4]
        relative = (x[:, :, 3] - target[:, :, 3]) / (0.2 + target[:, :, 3])
        loss = tf.reduce_mean(tf.math.log1p(12 * residual**2) * [2.0, 1.0, 0.8]) + tf.reduce_mean(mask * tf.math.log1p(30 * relative**2) + 0.55 * tf.maximum(0.9 * difference, -0.1 * difference))
        if refining:
            maximum = tf.nn.max_pool1d(x[:, :, :1], 3, 1, "SAME")[:, :, 0]
            loss += tf.reduce_mean(mask * (tf.math.log1p(90 * relative**2) + 0.55 * tf.math.log1p(60 * ((maximum - target[:, :, 3]) / (0.2 + target[:, :, 3])) ** 2)))
    optimizer.apply_gradients(zip(tape.gradient(loss, list(variables.values())), variables.values()))
    return loss


for i in range(len(dilations)):
    masks[i] = tf.Variable(tf.cast(variables[f"w{i}"] != 0, tf.float32) if outer else tf.ones_like(variables[f"w{i}"]), trainable=False)
for step in range(args.steps if outer else 0, 2 * args.steps):
    if step == args.steps:
        optimizer = tf.keras.optimizers.Adam(tf.keras.optimizers.schedules.CosineDecay(0.0007 if source else 0.002, args.steps, alpha=0.015), clipnorm=0.3)
        train = tf.function(train.python_function)
    if not outer and args.steps <= step < args.steps * 1.45 and step % 200 == 0:
        fraction = min(1, (step - args.steps + 200) / (0.4 * args.steps))
        budget = {"precision": 1199, "standard": 399, "nano": 99}[args.profile]
        ranks = []
        for i in masks:
            matrix = abs(variables[f"w{i}"].numpy())
            matrix /= np.maximum(matrix.max((0, 1)), 0.001)
            ranks.append(matrix.ravel())
        scores = np.concatenate(ranks)
        order = np.argsort(scores)
        live = np.ones_like(scores)
        live[order[: round((len(scores) - budget) * fraction)]] = 0
        for i, mask in masks.items():
            size = ranks[i].size
            mask.assign(live[:size].reshape(mask.shape))
            live = live[size:]

    stress = step > args.steps * 0.12 and rng.random() < (0.22 if step < args.steps else 0.09)
    width = rng.uniform(3, 12) if stress else rng.uniform(4, 6)
    if outer:
        width = rng.uniform(3, 4.2) if args.band == "narrow" else rng.uniform(5.8, 12)
    count = 32
    number = rng.integers(0, 11, count) if stress else rng.choice([0, 1, 2, 3], count, p=[0.05, 0.23, 0.65, 0.07])
    slots = 10 if stress else 3
    gaps = rng.uniform(0.2 if stress else 0.7, 5 if stress else 2.5, (count, slots)) * width
    centers = np.cumsum(gaps, axis=1)
    centers += rng.uniform(40, 48, (count, 1)) - (centers[:, :1] + centers[np.arange(count), np.maximum(0, number - 1), None]) / 2
    distance = np.arange(88)[None, :, None] - centers[:, None, :]
    heights = rng.uniform(0.35, 1.33, centers.shape)
    if stress:
        heights = np.exp(rng.uniform(np.log(0.04), np.log(2), centers.shape))
    heights *= np.arange(slots) < number[:, None]
    response = np.exp(-0.5 * (distance / width) ** 2)
    if stress:
        response[:16] = np.exp(-0.5 * (distance[:16] / width / np.where(distance[:16] > 0, 1.2, 1)) ** 2)
        if template is not None:
            response[16:] = np.interp(distance[16:] * 5 / width, np.arange(len(template)) - template.argmax(), template, left=0, right=0)
    clean = (response * heights[:, None]).sum(2)
    rms = rng.uniform(0.004, 0.07) if stress or rng.random() < 0.4 else 0.035
    signal = clean + rng.normal(0, rms, clean.shape)
    if stress:
        frequencies = np.fft.rfftfreq(88)
        pink = np.fft.irfft(np.fft.rfft(rng.normal(size=clean.shape)) / np.sqrt(frequencies + 0.01))
        signal += rms * (0.25 * pink + rng.normal(size=clean.shape) * np.sqrt(clean) + rng.uniform(-1, 1, (count, 1)) * np.linspace(-2, 2, 88) + np.sin(np.arange(88) * 0.24))
        scale = 2 ** rng.integers(4, 13)
        signal = np.round(np.clip(signal, -0.5, rng.uniform(1, 5)) * scale) / scale
    target = [(heights[:, None] * np.exp(-0.5 * (distance / (width * ratio)) ** 2)).sum(2) for ratio in (0.26, 0.18, 0.35)]
    nearest = np.where(heights[:, None] > 0, abs(distance), np.inf)
    target.append(np.take_along_axis(heights, nearest.argmin(2), axis=1))
    deviation = rng.uniform(-0.2, 0.2) if stress or rng.random() < 0.25 else rng.normal(0, 0.012)
    if step >= args.steps:
        target[3] = np.where(nearest.min(2) <= 1.25, target[3], 0)
    loss = train(
        signal=tf.constant(signal[..., None], tf.float32),
        target=tf.constant(np.stack(target, 2), tf.float32),
        width=tf.constant(np.clip(width * (1 + deviation), 3, 12) / (2 if args.band == "wide" else 1) - 5, tf.float32),
        noise=tf.constant(rms / 0.035 - 1, tf.float32),
        mask=tf.constant(nearest.min(2) < (1.25 if step < args.steps else 0.85), tf.float32),
        refining=step >= args.steps,
    )
    if step % 500 == 0 or step == 2 * args.steps - 1:
        print(step, float(loss), flush=True)
        np.savez(directory / f"v3-{args.profile}{suffix}.npz", **{k: v.numpy() * masks[int(k[1:])].numpy() if k.startswith("w") else v.numpy() for k, v in variables.items()})

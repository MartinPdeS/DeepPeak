"""Train the floating-point scientific reference on generated, labelled windows."""

import argparse
from pathlib import Path
import math
import mlx.core as mx
import numpy as np
from DeepPeak._scientific_network import initialize, infer, LENGTH, RATIO


def generate(*, rng, count, phase):
    """Synthesize mixtures, shape perturbations, electronics and continuous truth."""
    grid = np.arange(LENGTH)
    number = rng.choice([0, 1, 2, 3], count, p=[0.06, 0.22, 0.62, 0.1]) if phase > 0 else rng.integers(0, 2, count)
    spacing = rng.uniform(3.4 if phase >= 2 else 8, 14, (count, 1))
    spacing[: count // 3] = rng.uniform(3.6, 8, (count // 3, 1)) if phase >= 2 else spacing[: count // 3]
    centers = np.concatenate([-0.5 * spacing, 0.5 * spacing, spacing * 0.5 + rng.uniform(3, 12, (count, 1))], axis=1)
    centers += rng.uniform(17, 44, (count, 1))
    heights = rng.uniform(0.36, 1.34, centers.shape)
    if phase >= 3:
        weak = rng.random(count) < 0.32
        side = rng.integers(0, 2, count)
        heights[weak, side[weak]] = heights[weak, 1 - side[weak]] * rng.uniform(0.13, 0.5, weak.sum())
    heights *= np.arange(3) < number[:, None]
    width = np.full((count, 1), 5.0)
    asymmetry = np.zeros_like(width)
    ringing = np.zeros_like(width)
    if phase >= 4:
        varying = rng.random(count) < 0.35
        width[varying] = rng.uniform(4.15, 6, (varying.sum(), 1))
    if phase >= 5:
        shape = rng.random(count) < 0.16
        asymmetry[shape] = rng.uniform(-0.22, 0.28, (shape.sum(), 1))
        ringing[shape] = rng.uniform(-0.1, 0.12, (shape.sum(), 1))
    distance = grid[None, :, None] - centers[:, None, :]
    widths = width[:, None, :] * (1 + np.linspace(-1, 1, 3) * rng.normal(0, 0.02, (count, 1, 1)) * (rng.random((count, 1, 1)) < 0.1 if phase >= 4 else False))
    delta = distance / widths / (1 + asymmetry[:, None, :] * (distance > 0))
    tail = np.maximum(delta, 0)
    response = np.exp(-0.5 * delta**2) + ringing[:, None, :] * np.sin(3 * tail) * np.exp(-tail)
    baseline = np.zeros((count, LENGTH))
    rms = np.full((count, 1), 0.035 if phase else 0.008)
    if phase >= 1:
        varied = rng.random(count) < 0.42
        rms[varied] = rng.uniform(0.004, 0.075, (varied.sum(), 1))
    if phase >= 6:
        stress = rng.random(count) < 0.18
        baseline[stress] = rng.uniform(-0.05, 0.05, (stress.sum(), 1)) + rng.uniform(-0.04, 0.04, (stress.sum(), 1)) * np.linspace(-1, 1, LENGTH)
    clean = (response * heights[:, None, :]).sum(2) + baseline
    noise = rng.normal(size=clean.shape) * rms
    if phase >= 6:
        noise[stress, 1:] += 0.5 * noise[stress, :-1]
        noise[stress] += rng.normal(0, 0.012, (stress.sum(), LENGTH)) * np.sqrt(np.maximum(clean[stress], 0))
    signal = clean + noise
    if phase >= 6:
        signal[stress] = np.round(np.minimum(signal[stress], rng.uniform(1.7, 4, (stress.sum(), 1))) * 512) / 512
    target = (np.exp(-0.5 * (distance / (RATIO * widths)) ** 2) * heights[:, None, :]).sum(2)
    nearest = np.where(heights[:, None, :] > 0, abs(distance), np.inf)
    minimum = nearest.min(2)
    activity = np.exp(-0.5 * (minimum / 0.78) ** 2)
    indices = nearest.argmin(2)
    height = np.take_along_axis(heights, indices, axis=1)
    local_width = np.take_along_axis(widths[:, 0], indices, axis=1)
    labels = np.stack([target, clean, activity, height, minimum <= 1.05, local_width, baseline], axis=2)
    return tuple(value.astype(np.float32) for value in (signal, rms, labels, np.concatenate([asymmetry, ringing], axis=1)))


def objective(params, signal, noise, labels, shape):
    """Joint waveform, forward, spectral, event, response and uncertainty risk."""
    wave, height, center, error, width, base, asym, ring, restored, initial, middle = infer(xp=mx, parameters=params, signal=signal, noise=noise)
    target = labels[:, :, 0]
    active = labels[:, :, 2]
    true_height = labels[:, :, 3]
    mask = labels[:, :, 4]
    diff = wave - target
    relative = (height - true_height) / (0.12 + true_height)
    uncertainty = mx.stop_gradient(mx.abs(diff)) - error
    risk = mx.log1p(30 * diff**2) + 0.18 * ((initial - target) ** 2 + (middle - target) ** 2) + 2 * (restored - labels[:, :, 1]) ** 2
    risk += 0.9 * (center - active) ** 2 * (1 + 2 * active) + mask * mx.log1p(32 * relative**2)
    risk += 0.04 * (width - labels[:, :, 5]) ** 2 + 3 * (base - labels[:, :, 6]) ** 2 + 0.35 * mx.maximum(0.9 * uncertainty, -0.1 * uncertainty)
    spectral = mx.mean(mx.abs(mx.fft.rfft(wave) - mx.fft.rfft(target)), axis=1)
    losses = mx.mean(risk, axis=1) + 0.018 * spectral + 0.5 * mx.mean((mx.concatenate([asym, ring], axis=1) - shape) ** 2, axis=1)
    return mx.mean(losses), losses


@mx.compile
def update(params, first, second, rate, t, *batch):
    """Compute one clipped Adam step and retain per-example losses for replay."""
    (loss, losses), gradients = mx.value_and_grad(objective)(params, *batch)
    norm = mx.sqrt(sum(mx.sum(g * g) for g in gradients.values()))
    clip = mx.minimum(1.0, 0.5 / (norm + 1e-8))
    first = {k: 0.9 * first[k] + 0.1 * g * clip for k, g in gradients.items()}
    second = {k: 0.999 * second[k] + 0.001 * (g * clip) ** 2 for k, g in gradients.items()}
    effective = rate * mx.sqrt(1 - 0.999**t) / (1 - 0.9**t)
    return {k: p - effective * first[k] / (mx.sqrt(second[k]) + 1e-8) for k, p in params.items()}, first, second, loss, losses


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=20000)
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--seed", type=int, default=354018)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--gaussian", type=Path, help="Fine-tune a Scientific checkpoint for a calibrated Gaussian response.")
    args = parser.parse_args()
    if args.steps < 1 or args.batch < 8:
        parser.error("Use positive steps and at least eight windows per batch.")
    if args.output is None:
        args.output = Path("DeepPeak/weights/scientific-gaussian.npz" if args.gaussian else "DeepPeak/weights/scientific.npz")
    rng = np.random.default_rng(args.seed)
    params = {k: mx.array(v) for k, v in initialize(seed=args.seed).items()}
    if args.gaussian:
        with np.load(args.gaussian, allow_pickle=False) as archive:
            params = {key: mx.array(value) for key, value in archive.items()}
    first = {k: mx.zeros_like(v) for k, v in params.items()}
    second = {k: mx.zeros_like(v) for k, v in params.items()}
    replay = None
    for step in range(1, args.steps + 1):
        phase = 3 if args.gaussian else int(np.searchsorted([0.015, 0.035, 0.065, 0.1, 0.15, 0.2, 0.3], step / args.steps))
        batch = generate(rng=rng, count=args.batch, phase=phase)
        if phase == 7 and replay is not None:
            for field, hard in zip(batch, replay):
                field[: len(hard)] = hard
        rate = (0.00012 if args.gaussian else 0.00045) * min(1, step / 250) * (0.06 + 0.94 * math.cos(0.5 * math.pi * step / args.steps) ** 2)
        params, first, second, loss, losses = update(params, first, second, mx.array(rate), mx.array(float(step)), *[mx.array(value) for value in batch])
        mx.eval(params, first, second, loss, losses)
        if phase == 7:
            n = args.batch // 8
            hard = np.argsort(np.asarray(losses)[n:])[-n:] + n
            replay = tuple(field[hard] for field in batch)
        if step in (1, 50) or step % 500 == 0 or step == args.steps:
            print(step, phase, float(loss), flush=True)
            if not np.isfinite(float(loss)):
                raise RuntimeError("Training diverged.")
            temporary = args.output.with_suffix(".tmp.npz")
            np.savez(temporary, **{k: np.asarray(v) for k, v in params.items()})
            temporary.replace(args.output)

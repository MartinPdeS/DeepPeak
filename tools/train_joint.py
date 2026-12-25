"""Train a count classifier with conditional location and amplitude heads on isolated clusters."""

import argparse
from functools import partial
from pathlib import Path
import numpy as np
import mlx.core as mx
import mlx.optimizers as optim
from scipy.optimize import minimize_scalar
from scipy.special import logsumexp

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--steps", type=int, default=9500)
parser.add_argument("--output", type=Path, default=Path("DeepPeak/weights/joint.npz"))
args = parser.parse_args()
grid = np.arange(-32, 33)
basis = np.exp(-0.5 * ((grid[:, None] - np.linspace(-18, 18, 81)) / 5) ** 2)
projection = np.linalg.svd(basis, full_matrices=False)[0][:, :16] * np.array([0.3, 0.4, 0.6, 0.8, 1, 1.5, 2, 4, 6, 9, 12, 15, 16, 16, 16, 16])


def batch(*, rng, size):
    """Sample ordered positive pulses, including weak neighbors and blank controls."""
    count = rng.choice(5, size, p=[0.08, 0.22, 0.35, 0.2, 0.15])
    gaps = rng.uniform(3, 12, (size, 3))
    gaps[: size // 4] = rng.uniform(2, 6, (size // 4, 3))
    times = np.c_[np.zeros(size), gaps.cumsum(1)]
    span = times[np.arange(size), np.maximum(0, count - 1), None]
    times = (times - span / 2) * np.minimum(1, 26 / np.maximum(span, 1)) + rng.uniform(-3, 3, (size, 1))
    heights = rng.uniform(0.42, 1.32, times.shape)
    rows = np.flatnonzero(rng.random(size) < 0.35)
    heights[rows, (rng.random(len(rows)) * count[rows]).astype(int)] *= rng.uniform(0.24, 0.53, len(rows))
    heights *= np.arange(4) < count[:, None]
    clean = (np.exp(-0.5 * ((grid[:, None] - times[:, None, :]) / 5) ** 2) * heights[:, None, :]).sum(2)
    noise = rng.uniform(0.009, 0.068, (size, 1))
    observed = clean + noise * rng.normal(size=clean.shape)
    return [mx.array(arr, dtype=mx.float32) for arr in (np.c_[observed @ projection, noise / 0.035 - 1], np.eye(5)[count], times, heights, clean)]


rng = np.random.default_rng(81471)
weights = {}
for index, (width, out) in enumerate([(17, 96), (96, 96), (96, 96), (96, 37)]):
    weights[f"w{index}"] = mx.array(rng.normal(0, (1.6 / width) ** 0.5, (width, out)), dtype=mx.float32)
    weights[f"b{index}"] = mx.zeros(out)
optimizer = optim.Adam(learning_rate=optim.cosine_decay(0.002, args.steps, end=0.00004))
optimizer.init(weights)
state = [weights, optimizer.state]


def forward(*, weights, features):
    """Map projected measurements to count logits and ordered parameter proposals."""
    for index in range(4):
        features = features @ weights[f"w{index}"] + weights[f"b{index}"]
        if index < 3:
            features = features * mx.sigmoid(features)
    return features


def objective(weights, features, label, times, heights, clean):
    """Combine count likelihood, masked event error and Gaussian reconstruction loss."""
    output = forward(weights=weights, features=features)
    logits = output[:, :5]
    loss = mx.logsumexp(logits, axis=1) - mx.sum(logits * label, axis=1)
    params = mx.sum(output[:, 5:].reshape(-1, 4, 8) * label[:, 1:, None], axis=1)
    t = params[:, :4] * 6
    a = params[:, 4:] * (heights > 0)
    signal = mx.sum(mx.exp(-0.5 * ((mx.arange(-32, 33)[None, :, None] - t[:, None]) / 5) ** 2) * a[:, None], axis=2)
    risk = mx.log1p(((t - times) / 0.55) ** 2) + mx.log1p(((a - heights) / (0.08 + 0.06 * heights)) ** 2)
    losses = loss + 0.23 * mx.sum(risk * (heights > 0), axis=1) + 0.22 * mx.mean(mx.log1p(((signal - clean) / 0.06) ** 2), axis=1)
    return mx.mean(losses), losses


@partial(mx.compile, inputs=state, outputs=state)
def step(*values):
    """Train one batch and return per-example losses for replay."""
    (value, losses), grad = mx.value_and_grad(objective)(weights, *values)
    grad, _ = optim.clip_grad_norm(grad, 5.0)
    weights.update(optimizer.apply_gradients(grad, weights))
    return value, losses


replay = None
for iteration in range(args.steps):
    values = batch(rng=rng, size=256)
    if replay is not None:
        values = [mx.concatenate([arr[:224], old]) for arr, old in zip(values, replay)]
    score, losses = step(*values)
    hard = mx.argsort(losses[:224])[-32:]
    replay = [arr[hard] for arr in values]
    mx.eval(state, score, replay)
    if iteration % 1000 == 0:
        print(iteration, float(score), flush=True)
validation = batch(rng=np.random.default_rng(81472), size=8192)
logits = np.asarray(forward(weights=weights, features=validation[0]))[:, :5].astype(float)
labels = np.asarray(validation[1])
temperature = minimize_scalar(lambda scale: np.mean(logsumexp(logits / scale, axis=1) - (logits * labels).sum(1) / scale), bounds=(0.2, 4), method="bounded").x
print("temperature", temperature, "validation accuracy", np.mean(logits.argmax(1) == labels.argmax(1)))
np.savez(args.output, projection=projection, temperature=temperature, **{k: np.asarray(v) for k, v in weights.items()})

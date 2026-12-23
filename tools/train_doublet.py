"""Train the Gaussian Scientific doublet head on independent synthetic windows."""

import argparse
from functools import partial
from pathlib import Path
import numpy as np
import mlx.core as mx
import mlx.optimizers as optim
from DeepPeak._doublet import GRID, predict


def loss(parameters, projection, signals, noise, centers, levels, clean):
    """Joint robust location, relative height, forward and error-scale loss."""
    times, heights, reconstructed, logs = predict(xp=mx, weights={**parameters, "projection": projection}, signal=signals, noise=noise)
    delta = times - centers
    difference = heights - levels
    risk = mx.log1p((delta / 0.35) ** 2) + 2 * mx.log1p((difference / (0.095 * levels + 0.002)) ** 2)
    errors = mx.stop_gradient(mx.abs(mx.concatenate([delta, difference], axis=1)))
    scales = mx.clip(logs, -7, 2)
    return mx.mean(risk) + 0.1 * mx.mean(((reconstructed - clean) / noise) ** 2) + 0.18 * mx.mean(scales + errors * mx.exp(-scales))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=18000)
    parser.add_argument("--output", type=Path, default=Path("DeepPeak/weights/doublet.npz"))
    args = parser.parse_args()
    rng = np.random.default_rng(216807)
    basis = np.exp(-0.5 * ((GRID[:, None] - np.linspace(-10, 10, 101)) / 5) ** 2)
    projection = mx.array(np.linalg.svd(basis, full_matrices=False)[0][:, :9] * np.array([0.3, 0.5, 1, 3, 7, 12, 16, 16, 16]), dtype=mx.float32)
    parameters = {}
    channels = [10, 128, 128, 128, 128, 6]
    for index, (inputs, outputs) in enumerate(zip(channels, channels[1:])):
        parameters[f"w{index}"] = mx.array(rng.normal(0, (1.6 / inputs) ** 0.5, (inputs, outputs)), dtype=mx.float32)
        parameters[f"b{index}"] = mx.zeros(outputs)
    optimizer = optim.Adam(learning_rate=optim.cosine_decay(0.0018, args.steps, end=0.000025))
    optimizer.init(parameters)
    state = [parameters, optimizer.state]

    @partial(mx.compile, inputs=state, outputs=state)
    def step(*batch):
        """Apply one differentiable variable-projection update."""
        value, gradients = mx.value_and_grad(loss)(parameters, projection, *batch)
        gradients, _ = optim.clip_grad_norm(gradients, 5.0)
        parameters.update(optimizer.apply_gradients(gradients, parameters))
        return value

    count = 256
    for iteration in range(args.steps):
        gaps = rng.uniform(3.1, 13, (count, 1))
        centers = rng.uniform(-2.2, 2.2, (count, 1)) + gaps * np.array([-0.5, 0.5])
        heights = rng.uniform(0.42, 1.32, (count, 2))
        weak = rng.random(count) < 0.28
        side = rng.integers(2, size=count)
        heights[weak, side[weak]] = heights[weak, 1 - side[weak]] * rng.uniform(0.16, 0.48, weak.sum())
        noise = rng.uniform(0.009, 0.068, (count, 1))
        clean = np.sum(np.exp(-0.5 * ((GRID[None, :, None] - centers[:, None, :]) / 5) ** 2) * heights[:, None, :], axis=2)
        signal = clean + noise * rng.normal(size=clean.shape)
        value = step(*[mx.array(array, dtype=mx.float32) for array in (signal, noise, centers, heights, clean)])
        mx.eval(state, value)
        if iteration % 1000 == 0 or iteration == args.steps - 1:
            print(iteration, float(value), flush=True)
            if not np.isfinite(float(value)):
                raise RuntimeError("Training diverged.")
            np.savez(args.output, projection=np.asarray(projection), **{k: np.asarray(v) for k, v in parameters.items()})

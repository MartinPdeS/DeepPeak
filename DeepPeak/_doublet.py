"""Continuous doublet regression shared by MLX training and NumPy inference."""

import numpy as np

GRID = np.arange(-21, 22, dtype=np.float32)


def solve(*, xp, positions, signal):
    """Project onto two unit-height Gaussians using the analytic normal equations."""
    offsets = (xp.array(GRID)[None, :, None] - positions[:, None, :]) / 5
    basis = xp.exp(-0.5 * offsets**2)
    left, right = basis[:, :, 0], basis[:, :, 1]
    aa = xp.sum(left * left, axis=1)
    ab = xp.sum(left * right, axis=1)
    bb = xp.sum(right * right, axis=1)
    first = xp.sum(left * signal, axis=1)
    second = xp.sum(right * signal, axis=1)
    determinant = xp.maximum(aa * bb - ab * ab, 1e-5)
    heights = xp.stack([bb * first - ab * second, aa * second - ab * first], axis=1) / determinant[:, None]
    return heights, xp.sum(basis * heights[:, None, :], axis=2)


def predict(*, xp, weights, signal, noise):
    """Predict ordered continuous centers, projected heights and log error scales."""
    features = xp.concatenate([signal @ weights["projection"], noise / 0.035 - 1], axis=1)
    for index in range(4):
        values = features @ weights[f"w{index}"] + weights[f"b{index}"]
        features = values * xp.sigmoid(values) if xp is not np else values / (1 + xp.exp(xp.clip(-values, -60, 60)))
    output = features @ weights["w4"] + weights["b4"]
    midpoint = output[:, :1]
    half = 4 + 3.45 * xp.tanh(output[:, 1:2] / 3.45)
    positions = xp.concatenate([midpoint - half, midpoint + half], axis=1)
    heights, reconstruction = solve(xp=xp, positions=positions, signal=signal)
    return positions, heights, reconstruction, output[:, 2:]


def estimate(*, windows, noise, weights):
    """Average mirrored predictions, then solve once on the observed sample grid."""
    estimates = []
    errors = []
    for direction in (1, -1):
        times, _, _, logs = predict(xp=np, weights=weights, signal=windows[:, ::direction], noise=noise)
        estimates.append(times[:, ::direction] * direction)
        errors.append(np.exp(np.clip(logs, -7, 2)).reshape(-1, 2, 2)[:, :, ::direction].reshape(-1, 4))
    times = np.mean(estimates, axis=0)
    heights, forward = solve(xp=np, positions=times, signal=windows)
    return times, heights, forward, np.mean(errors, axis=0)


# Simultaneous 90% interval multiplier from tools/evaluate_doublet.py.
CALIBRATION = 2.571725210545892


def trials(*, noise, gap, weak, count, seed, backend, width=5):
    """Yield per-record scores for independent guarded Gaussian pairs."""
    from .scientific import Scientific
    from .core.types import Trace
    from .study import _trials

    times, heights, signals, _ = _trials(width=width, noise=noise, gap=gap, trials=count, seed=seed + int(noise * 10000) + 10000 * weak, weak=weak, target_ratio=0.26)
    padded = np.pad(signals, ((0, 0), (48, 48)))
    model = Scientific(response="gaussian", noise_std=noise, backend=backend)
    result = model.deconvolve(Trace(signal=padded.ravel(), sampling_rate=1e6))
    original = result.events
    refined = result.refine_doublets()
    for index, truth in enumerate(times):
        start = index * padded.shape[1] + 48
        indices = np.flatnonzero((original.positions >= start) & (original.positions < start + 128))
        record = dict(noise=noise, gap=gap, weak=weak, trial=index, selected=False, score=np.nan)
        for label, events in [("original", original), ("refined", refined.events)]:
            record[label] = False
            record[label + "_mae"] = np.nan
            if len(indices) == 2:
                dt = abs(events.positions[indices] - start - truth)
                dh = abs(events.heights[indices] - heights[index])
                record[label] = bool((dt <= 2).all() and (dh <= 0.1 * heights[index]).all())
                record[label + "_mae"] = dt.mean()
                if label == "refined" and refined.refined[indices].all():
                    record["selected"] = True
                    record["score"] = CALIBRATION * max(np.max(dt / refined.timing_radius[indices]), np.max(dh / refined.height_radius[indices]))
        yield record

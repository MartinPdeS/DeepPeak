"""Shared NumPy and MLX floating-point forward model for 64-sample windows."""

import numpy as np

LENGTH = 64
ITERATIONS = 8
RATIO = 0.26
# Per-token channel mixing at scales of four, eight and sixteen samples.
LAYERS = {"in": (12, 64), "down": (128, 128), "deep": (256, 192), "attention": (192, 192), "up": (192, 256), "decode": (128, 128), "out": (64, 48), "correct": (15, 24), "update": (24, 1)}
for level, channels in enumerate((64, 128, 192, 128, 64)):
    for block in range(2):
        LAYERS[f"context{level}_{block}"] = (channels if level == 2 else channels * 3, channels)
        LAYERS[f"mix{level}_{block}"] = (channels, channels)


def initialize(*, seed):
    """Initialize deterministic residual blocks with small output corrections."""
    rng = np.random.default_rng(seed)
    parameters = {}
    for name, (inputs, outputs) in LAYERS.items():
        factor = 0.2 if name.startswith("mix") or name in ("update", "attention") else 1.0
        parameters[name] = rng.normal(0, factor / np.sqrt(inputs), (inputs, outputs)).astype(np.float32)
        parameters[name + "_bias"] = np.zeros(outputs, np.float32)
    return parameters


def infer(*, xp, parameters, signal, noise):
    """Return all learned heads and forward residuals for normalized input batches."""

    def linear(values, name):
        """Apply one shared affine transform along the channel axis."""
        if xp is np:
            return (values.reshape(-1, values.shape[-1]) @ parameters[name] + parameters[name + "_bias"]).reshape(*values.shape[:-1], -1)
        return values @ parameters[name] + parameters[name + "_bias"]

    def activate(values):
        """Smooth rectifier with a bounded negative slope."""
        return values * xp.sigmoid(values) if xp is not np else values / (1 + np.exp(np.clip(-values, -70, 70)))

    def adjacent(values):
        """Concatenate adjacent tokens without joining opposite edges."""
        return xp.concatenate([xp.concatenate([values[:, :1], values[:, :-1]], axis=1), values, xp.concatenate([values[:, 1:], values[:, -1:]], axis=1)], axis=-1)

    batch = signal.shape[0]
    samples = xp.arange(LENGTH, dtype=xp.float32)
    offsets = samples[None, :] - samples[:, None]
    smooth = xp.exp(-0.5 * (offsets / 1.5) ** 2)
    smoothed = signal @ (smooth / xp.sum(smooth, axis=0))
    features = xp.stack([signal, 10 * (signal - smoothed), signal * 0 + noise / 0.035 - 1], axis=2)
    x = linear(features.reshape(batch, 16, 12), "in")
    skips = []
    for level in range(5):
        if level in (1, 2):
            skips.append(x)
            x = linear(x.reshape(batch, x.shape[1] // 2, -1), "down" if level == 1 else "deep")
        if level == 2:
            q, k, v = xp.split(linear(x, "attention"), 3, axis=-1)
            scores = (q @ xp.transpose(k, (0, 2, 1))) / 8
            weights = xp.exp(scores - xp.max(scores, axis=-1, keepdims=True))
            x = x + xp.concatenate([weights @ v / xp.sum(weights, axis=-1, keepdims=True)] * 3, axis=-1)
        if level in (3, 4):
            skip = skips.pop()
            x = skip + linear(x, "up" if level == 3 else "decode").reshape(skip.shape)
        for block in range(2):
            z = x * xp.rsqrt(xp.mean(x * x, axis=-1, keepdims=True) + 0.01) if xp is not np else x / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + 0.01)
            features = linear(z if level == 2 else adjacent(z), f"context{level}_{block}")
            x = x + linear(activate(features), f"mix{level}_{block}")
    heads = linear(x, "out").reshape(batch, LENGTH, 12)
    estimate = heads[:, :, 0]
    height = heads[:, :, 1]
    timing = heads[:, :, 2]
    error = heads[:, :, 3]
    # Infer a common response with a small local width correction.
    global_params = xp.mean(heads[:, :, 4:8], axis=1)
    width = 5 + 0.9 * xp.tanh(global_params[:, 0:1]) + 0.35 * xp.tanh(heads[:, :, 8])
    baseline = 0.1 * xp.tanh(global_params[:, 1:2]) + 0.05 * xp.tanh(heads[:, :, 9])
    asymmetry = 0.3 * xp.tanh(global_params[:, 2:3])
    ringing = 0.15 * xp.tanh(global_params[:, 3:4])
    delta = offsets[None, :, :] / (width[:, :, None] * (1 + asymmetry[:, :, None] * (offsets > 0)))
    tail = xp.maximum(delta, 0)
    response = xp.exp(-0.5 * delta**2 / (1 - RATIO**2)) + ringing[:, :, None] * xp.sin(3 * tail) * xp.exp(-tail)
    response = response / (RATIO * xp.sum(response, axis=2, keepdims=True) + 1e-6)
    initial = estimate
    corrections = []
    for step in range(ITERATIONS):
        positive = xp.maximum(estimate, 0)
        residual = signal - baseline - (positive[:, None, :] @ response)[:, 0, :]
        gradient = (response @ residual[:, :, None])[:, :, 0]
        state = xp.stack([estimate, initial, residual, gradient, timing], axis=2)
        update = linear(activate(linear(adjacent(state), "correct")), "update")[:, :, 0]
        estimate = estimate + 0.04 * gradient + 0.16 * update
        if step == 3:
            corrections.append(xp.maximum(estimate, 0))
    waveform = xp.maximum(estimate, 0)
    restored = (waveform[:, None, :] @ response)[:, 0, :] + baseline
    return waveform, height, timing, error, width, baseline, asymmetry, ringing, restored, xp.maximum(initial, 0), corrections[0]

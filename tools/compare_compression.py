"""Screen one-stage depthwise and structured pruning against quantized V4 inference."""

import numpy as np
from DeepPeak.fpga import Pipeline, Layer, DisconnectedLayer
from DeepPeak.study import evaluate

for variant in ("uniform", "mixed6", "mixed4", "shift", "depthwise", "channel"):
    try:
        core = Pipeline(model="v4-precision", arithmetic="mixed" if variant.startswith("mixed") else ("shift" if variant == "shift" else "uniform"), weight_bits=int(variant[-1]) if variant.startswith("mixed") else 8)
    except DisconnectedLayer:
        print(variant, "disconnected")
        continue
    stage = core.layers[1]
    kernel = stage.weights.astype(float) / 64
    taps, channels, outputs = kernel.shape
    if variant == "depthwise":
        spatial = np.zeros((taps, channels, channels))
        mixing = np.zeros((1, channels, outputs))
        for index in range(channels):
            left, values, right = np.linalg.svd(kernel[:, index, :], full_matrices=False)
            spatial[:, index, index] = left[:, 0] * np.sqrt(values[0])
            mixing[0, index, :] = right[0] * np.sqrt(values[0])
        spatial, mixing = [np.clip(np.floor(matrix * 64 + 0.5), -128, 127).astype(np.int8) for matrix in (spatial, mixing)]
        core.layers[1:2] = [Layer(spatial, np.zeros(channels, dtype=int), stage.spacing, (False,) * channels), Layer(mixing, stage.bias, 1, stage.rectified)]
    if variant == "channel":
        keep = np.argsort(np.linalg.norm(kernel, axis=(0, 1)))[1:]
        following = core.layers[2]
        core.layers[1] = Layer(stage.weights[:, :, keep], stage.bias[keep], stage.spacing, (True,) * len(keep))
        core.layers[2] = Layer(following.weights[:, keep, :], following.bias, following.spacing, following.rectified)
    row = evaluate(core=core, width=5, noise=0.035, gap=8, trials=256, seed=315882)
    print(variant, row["products"], row["latency"], row["hardware_joint"], flush=True)

"""Compare a Tiny candidate with shipped networks on separate development records."""

import argparse
import numpy as np
from DeepPeak.fpga import Pipeline


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("weights")
    args = parser.parse_args()
    rng = np.random.default_rng(433138)
    for sigma in (4.0, 4.5, 5.0, 5.5, 6.0):
        positions = rng.uniform(46, 54, (512, 1)) + np.column_stack([np.zeros(512), rng.uniform(3, 18, 512)])
        heights = rng.uniform(0.35, 1.32, positions.shape)
        distance = np.arange(128)[None, :, None] - positions[:, None, :]
        signal = (heights[:, None, :] * np.exp(-0.5 * (distance / sigma) ** 2)).sum(2)
        target = (heights[:, None, :] * np.exp(-0.5 * (distance / (0.3 * sigma)) ** 2)).sum(2)
        adc = np.floor(4096 * (signal + rng.normal(0, 0.035, signal.shape)) + 0.5).astype(int)
        for label, weights in (("tiny", None), ("candidate", args.weights)):
            core = Pipeline(model="tiny", weights=weights, sigma=sigma)
            waveform = core.run(adc=adc.ravel())["waveform"][core.latency :].reshape(signal.shape) / 4096
            print(sigma, label, "RMSE", np.sqrt(np.mean((waveform[:, 23:-23] - target[:, 23:-23]) ** 2)))

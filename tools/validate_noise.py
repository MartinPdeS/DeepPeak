"""Compare frozen and noise-conditioned biases on independent synthetic records."""

import numpy as np
from DeepPeak.fpga import Pipeline

if __name__ == "__main__":
    rng = np.random.default_rng(99831892)
    for model in ("tiny", "standard", "xl"):
        for noise in (0.005, 0.02, 0.05, 0.07):
            errors = []
            for width in (4, 5, 6):
                positions = rng.uniform(45, 55, (128, 1)) + np.column_stack([np.zeros(128), rng.uniform(3.5, 16, 128)])
                heights = rng.uniform(0.36, 1.32, (128, 2))
                distance = np.arange(128)[None, :, None] - positions[:, None, :]
                signals = (np.exp(-0.5 * (distance / width) ** 2) * heights[:, None, :]).sum(2)
                target = (np.exp(-0.5 * (distance / (0.3 * width)) ** 2) * heights[:, None, :]).sum(2)
                adc = np.rint(4096 * (signals + rng.normal(0, noise, signals.shape))).astype(int)
                row = []
                for adjust in (False, True):
                    core = Pipeline(model=model, sigma=width, noise_ratio=noise if adjust else None)
                    output = core.run(adc=adc.ravel())["waveform"][core.latency :].reshape(target.shape) / 4096
                    row.append(np.mean((target[:, 23:-23] - output[:, 23:-23]) ** 2))
                errors.append(row)
            print(model, noise, np.sqrt(np.mean(errors, 0)))

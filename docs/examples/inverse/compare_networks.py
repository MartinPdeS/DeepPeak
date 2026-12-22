"""
Compare three neural deconvolution models
=========================================

How close can two pulses get before the network misses one? Compare the
unrolled CNN, U-Net and set predictor on the same simulated measurements.
All three use bundled weights with Gaussian refinement disabled.
"""

# %%
# Generate matched trials
# -----------------------
# Each trial has two pulses with heights 150 and 105 mV and a Gaussian
# sigma of five samples. Use the same noise and sub-sample shift for
# all three networks at each separation.
import matplotlib.pyplot as plt
import numpy as np
import DeepPeak as dp
from TypedUnit import ureg

rng = np.random.default_rng(905)
samples = np.arange(128)
gaps = np.arange(4, 15, 2)
trials = 32
kernel = dp.kernels.Gaussian(sigma=5, amplitude=150 * ureg.mV)
models = {"Unrolled CNN": "unrolled", "U-Net": "unet", "Set predictor": "set"}
detectors = [
    dp.detectors.NeuralDeconvolution(model=name, kernel=kernel, refine=False)
    for name in models.values()
]

# %%
# Count correctly resolved pairs
# ------------------------------
# Require exactly two events and match them in arrival order. Both
# positions must lie within two samples of their true centers.
successes = np.zeros((len(detectors), len(gaps)), dtype=int)
for column, gap in enumerate(gaps):
    for trial in range(trials):
        truth = rng.uniform(56, 72) + np.array([-gap / 2, gap / 2])
        shapes = np.exp(-0.5 * ((samples[:, None] - truth) / 5) ** 2)
        signal_mv = shapes @ [150, 105] + rng.normal(0, 5.25, samples.size)
        trace = dp.Trace(signal=signal_mv * ureg.mV, sampling_rate=2 * ureg.MHz)
        for row, detector in enumerate(detectors):
            positions = np.sort(trace.detect(detector).positions)
            if positions.size == 2 and np.all(abs(positions - truth) <= 2):
                successes[row, column] += 1

# %%
# Read the resolution curves
# --------------------------
# One trial changes the result by about three percentage points. This
# small comparison measures localization under one noise model. It does
# not measure height accuracy or false splits on single-pulse controls.
figure, axis = plt.subplots(figsize=(7, 3.6), layout="constrained")
for label, counts, style in zip(models, successes, ["o-", "s--", "^:"]):
    print(label, "pairs resolved out of", trials, counts)
    axis.plot(gaps, 100 * counts / trials, style, linewidth=2, label=label)
axis.set(
    xlabel="Pulse separation (samples)",
    ylabel="Pairs resolved (%)",
    xticks=gaps,
    ylim=(-5, 105),
)
axis.legend(frameon=False)
plt.show()

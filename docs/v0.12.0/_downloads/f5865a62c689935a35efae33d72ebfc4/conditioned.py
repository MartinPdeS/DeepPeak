"""
Compare direct CNN outputs on a crowded trace
===============================================

All three networks see exactly the same noisy voltage samples. Dashed
orange curves are simulated targets. Only the last row displays a
forward projection. No event locator is used to draw the CNN outputs.
"""

import matplotlib.pyplot as plt
import numpy as np
import DeepPeak as dp
from TypedUnit import ureg

# %%
# Generate a 200 µs record
# --------------------------
# The instrument has a Gaussian response with a 2.5 µs standard deviation.
# Include a weak neighbour, a triplet and a pair only 2 µs apart.
samples = np.arange(400)
time_us = samples / 2
centers_us = [14, 33, 37, 57, 64, 83, 86, 108, 128, 132, 136, 155, 157, 179, 184]
heights_mv = [118, 150, 105, 78, 144, 125, 95, 155, 95, 135, 85, 140, 80, 90, 142]
distance = time_us[:, None] - centers_us
noisy = np.exp(-0.5 * (distance / 2.5)**2) @ heights_mv
noisy += np.random.default_rng(42).normal(0, 5.25, len(samples))
trace = dp.Trace(signal=noisy * ureg.mV, sampling_rate=2 * ureg.MHz)

# %%
# Compare the three pretrained networks
# ----------------------------------------
# The input width is the same for every pulse. At 2 MHz it spans five
# samples. The gain maps a 150 mV reference pulse to 4096 ADC counts.
models = [
    network(sigma=2.5 * ureg.us, amplitude=150 * ureg.mV)
    for network in (dp.models.WaveformTiny, dp.models.Waveform, dp.models.WaveformXL)
]
results = dp.compare(trace=trace, models=models)

# %%
# Inspect the actual output and the residual
# ------------------------------------------
# Only evaluation uses the true pulse parameters. A small residual can
# coexist with an unresolved doublet. Inspect 155–157 µs in particular.
target = np.exp(-0.5 * (distance / 0.75)**2) @ heights_mv
figure, axes = plt.subplots(5, 1, figsize=(12, 8), sharex=True, constrained_layout=True)
axes[0].plot(time_us, noisy, color="#1e3952", lw=1.5)
axes[0].fill_between(time_us, noisy, color="#b4cfe4", alpha=0.36)
axes[0].set_title("Measured input    /    15 simulated pulses", loc="left", weight="bold")
for axis, result in zip(axes[1:4], results):
    output = result.deconvolved.m_as("mV")
    error = np.sqrt(np.mean((output - target)**2))
    axis.plot(time_us, output, color="#6237bb", lw=2, label="CNN output")
    axis.plot(time_us, target, "--", color="#ce5015", lw=1.5, label="Target")
    axis.set_title(f"{result.model.upper()}    /    RMSE {error:.2f} mV", loc="left", weight="bold")
    axis.set_ylim(-8, 205)
axes[1].legend(frameon=False, loc="upper right", ncols=2, bbox_to_anchor=(1, 1.32))
axes[-1].plot(time_us, results[1].residual.m_as("mV"), color="#087e75", lw=1.3)
axes[-1].set_title("Standard    /    Input minus reconvolution", loc="left", weight="bold")
for axis in axes:
    axis.axvspan(150, 162, color="#ede8fb", zorder=-1)
    axis.spines[["right", "top"]].set_visible(False)
    axis.set(ylabel="mV", xlim=(0, 200), xticks=np.arange(0, 201, 20))
    axis.grid(axis="y", alpha=0.2)
axes[-1].set_xlabel("Time (µs)")
plt.show()

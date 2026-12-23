"""
See the Scientific network recover overlapping pulses
===========================================================

Compare three direct neural waveforms against a known target on a 200 µs
synthetic record. The input standard deviation is 2.5 µs. The target
preserves isolated heights and reduces that width to 0.65 µs.
"""

import matplotlib.pyplot as plt
import numpy as np
from TypedUnit import ureg
import DeepPeak as dp

time_us = np.arange(400) / 2
centers_us = [14, 33, 37, 57, 64, 83, 86, 108, 128, 132, 136, 155, 157, 179, 184]
heights_mv = [118, 150, 105, 78, 144, 125, 95, 155, 95, 135, 85, 140, 80, 90, 142]
distance = (time_us[:, None] - centers_us) / 2.5
clean = np.exp(-0.5 * distance**2) @ heights_mv
measured = clean + np.random.default_rng(42).normal(0, 5.25, len(time_us))
trace = dp.Trace(signal=measured * ureg.mV, sampling_rate=2 * ureg.MHz)
target = np.exp(-0.5 * (distance / 0.26)**2) @ heights_mv

# %%
# Compare the waveform samples
# ----------------------------
# The curves below come directly from the models. Inspect the doublet at
# 33 and 37 µs, the triplet near 132 µs and the tighter pair near 156 µs.
# A small reconstruction residual alone cannot distinguish every overlap.
figure, axes = plt.subplots(5, 1, figsize=(12, 10), sharex=True, layout="constrained")
figure.suptitle("Overlapping pulses   /   200 µs at 2 MHz", weight="bold", fontsize=16)
axes[0].plot(time_us, measured, color="#183859", label="Measured")
settings = dict(sigma=2.5 * ureg.us, amplitude=150 * ureg.mV, noise_std=5.25 * ureg.mV)
models = [dp.models.Streaming(**settings), dp.models.Scientific(response="gaussian", **settings), dp.models.Scientific(**settings)]
for axis, model, color in zip(axes[1:4], models, ("#6337a9", "#175fa6", "#007570")):
    result = model.deconvolve(trace)
    voltage = result.deconvolved.m_as("mV")
    axis.plot(time_us, voltage, color=color, linewidth=1.8, label=model.name)
    axis.plot(time_us, target, "--", color="#ce5421", linewidth=1.35, label="Target")
    print(model.name, "RMS error (mV)", np.sqrt(np.mean((voltage - target)**2)))

error = result.uncertainty.m_as("mV")
axes[3].fill_between(time_us, np.maximum(0,voltage-error), voltage+error, color="#007570", alpha=.17, label="Estimated error")
axes[0].plot(time_us, result.reconvolved.m_as("mV"), "--", color="#008773", label="Reconstruction")
axes[4].plot(time_us, voltage-target, color="#007570", label="Scientific − target")
axes[4].axhline(0, color="#183859", lw=.8)
axes[4].set_xlabel("Time (µs)")
for axis in axes:
    axis.set(xlim=(0, 200), ylabel="Voltage (mV)")
    axis.grid(alpha=0.15)
    axis.spines[["top", "right"]].set_visible(False)
    axis.legend(loc="center left", bbox_to_anchor=(1, 0.5), frameon=False)
plt.show()

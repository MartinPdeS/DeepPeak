"""
Compare direct V3 and V4 outputs on a long acquisition
=======================================================

The input contains overlapping Gaussians of width 2.5 µs. Both networks
receive the same noisy voltage samples. The dashed curve gives the known
0.26σ target. No peak detection or fitting enters either output.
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
# Inspect the samples
# -------------------
# Compare the weak neighbour around 37 µs, the triplet near 132 µs
# and the nearly coincident pulses around 156 µs. The width estimate is
# trained around arrivals only. The last panel shows it where the main
# waveform exceeds 30 mV.
figure, axes = plt.subplots(4, 1, figsize=(12, 8), sharex=True, layout="constrained")
figure.suptitle("Neural deconvolution   /   200 µs at 2 MHz", weight="bold", fontsize=16)
axes[0].plot(time_us, measured, color="#183859", label="Measured")
axes[0].plot(time_us, clean, "--", color="#d86527", label="Clean input")
for axis, network, color in zip(axes[1:3], (dp.models.WaveformV3, dp.models.WaveformV4), ("#6337a9", "#007570")):
    model = network(sigma=2.5 * ureg.us, amplitude=150 * ureg.mV, noise_std=5.25 * ureg.mV)
    result = model.deconvolve(trace)
    voltage = result.deconvolved.m_as("mV")
    axis.plot(time_us, voltage, color=color, linewidth=1.8, label=model.name)
    axis.plot(time_us, target, "--", color="#d86527", linewidth=1.2, label="Target")
    print(model.name, "RMS error (mV)", np.sqrt(np.mean((voltage - target)**2)))
axes[-1].scatter(time_us[voltage > 30], result.local_width[voltage > 30], s=10, color="#007570", label="V4 width")
axes[-1].axhline(5, color="#d86527", ls="--", label="True width")
axes[-1].set(xlabel="Time (µs)", ylim=(3, 7))
for axis in axes:
    axis.set(xlim=(0, 200), ylabel="σ (samples)" if axis is axes[-1] else "Voltage (mV)")
    axis.grid(alpha=0.15)
    axis.spines[["top", "right"]].set_visible(False)
    axis.legend(loc="center left", bbox_to_anchor=(1, 0.5), frameon=False)
plt.show()

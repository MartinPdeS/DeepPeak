"""
See the five direct V3 outputs
==============================

Compare the same acquisition as the V2 example. The dashed targets use
known arrivals. No peak finder or fit contributes to the solid traces.
"""

import matplotlib.pyplot as plt
import numpy as np
from TypedUnit import ureg
import DeepPeak as dp

time_us = np.arange(400) / 2
centers_us = [14, 33, 37, 57, 64, 83, 86, 108, 128, 132, 136, 155, 157, 179, 184]
heights_mv = [118, 150, 105, 78, 144, 125, 95, 155, 95, 135, 85, 140, 80, 90, 142]
distance = time_us[:, None] - centers_us
measured = np.exp(-0.5 * (distance / 2.5) ** 2) @ heights_mv
measured += np.random.default_rng(42).normal(0, 5.25, len(time_us))
trace = dp.Trace(signal=measured * ureg.mV, sampling_rate=2 * ureg.MHz)
network = dp.models.WaveformV3(sigma=2.5 * ureg.us, amplitude=150 * ureg.mV, noise_std=5.25 * ureg.mV)
result = network.deconvolve(trace)

# %%
# Read the voltage traces
# -----------------------
# The height head is trained only near pulse centers. The error head refers
# to the main waveform. Inspect the close pair near 156 µs and the three
# pulses near 132 µs.
figure, axes = plt.subplots(5, 1, sharex=True, figsize=(13, 9), layout="constrained")
figure.suptitle("Overlapping pulses   /   V3 precision at 2 MHz", fontsize=17, weight="bold")
axes[0].plot(time_us, measured, color="#153652", label="Noisy input")
axes[0].plot(time_us, np.exp(-0.5 * (distance / 2.5) ** 2) @ heights_mv, "--", color="#dc6628", label="Clean input")
for axis, values, ratio, name, color in zip(
    axes[1:4],
    (result.high_resolution, result.deconvolved, result.high_fidelity),
    (0.18, 0.26, 0.35),
    ("High resolution", "Main output", "High fidelity"),
    ("#006b70", "#5741aa", "#2463a3"),
):
    target = np.exp(-0.5 * (distance / (2.5 * ratio)) ** 2) @ heights_mv
    axis.plot(time_us, values.m_as("mV"), color=color, linewidth=1.8, label=name)
    axis.plot(time_us, target, "--", color="#dc6628", linewidth=1.3, label=f"Target · {ratio}σ")
axes[4].plot(time_us, result.amplitude.m_as("mV"), color="#006b70", label="Height head")
axes[4].plot(time_us, result.uncertainty.m_as("mV"), color="#b04060", label="Error head")
axes[4].scatter(centers_us, heights_mv, color="#dc6628", s=14, label="True heights", zorder=4)
for axis in axes:
    axis.set(ylabel="mV", xlim=(0, 200))
    axis.spines[["right", "top"]].set_visible(False)
    axis.grid(alpha=0.15)
    axis.legend(loc="center left", bbox_to_anchor=(1, 0.5), frameon=False)
axes[-1].set_xlabel("Time (µs)")
plt.show()

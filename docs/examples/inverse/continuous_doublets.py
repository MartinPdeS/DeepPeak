"""
Estimate fractional arrival times and heights
==================================================

A 2 MHz digitizer samples two Gaussian doublets. The first pair is
two microseconds apart and the second is four microseconds apart.
Each pulse has a standard deviation of 2.5 µs. Known synthetic centers
and heights enter the evaluation only.
"""

import matplotlib.pyplot as plt
import numpy as np
from TypedUnit import ureg
import DeepPeak as dp

time_us = np.arange(240) / 2
centers_us = np.array([30.15, 32.15, 83.3, 87.3])
heights_mv = np.array([145, 95, 140, 105])
distance = (time_us[:, None] - centers_us) / 2.5
clean_mv = np.exp(-0.5 * distance**2) @ heights_mv
measurement_mv = clean_mv + np.random.default_rng(42).normal(0, 5.25, len(time_us))
trace = dp.Trace(signal=measurement_mv * ureg.mV, sampling_rate=2 * ureg.MHz)

# %%
# Estimate the waveform and the event parameters separately
# -----------------------------------------------------------
# The Gaussian readout assumes an independently calibrated width of five
# samples. Refining the events preserves the original network waveform.
model = dp.models.Scientific(response="gaussian", sigma=2.5 * ureg.us, amplitude=150 * ureg.mV, noise_std=5.25 * ureg.mV)
result = model.deconvolve(trace)
pairs = result.refine_doublets()
mask = pairs.refined
print("Refined times (µs)", pairs.events.positions[mask] / 2)
print("Refined heights (mV)", pairs.events.amplitudes.m_as("mV")[mask])
print("Time half-widths (µs)", pairs.timing_radius[mask] / 2)
print("Height half-widths (mV)", pairs.height_radius.m_as("mV")[mask])

# %%
# Compare the two degrees of overlap
# -----------------------------------
# The bottom panels show event estimates with simultaneous error bars.
# Calibration targets 90% coverage across selected synthetic doublets.
# A missing or extra event remains a detection error.
target_mv = np.exp(-0.5 * (distance / 0.26)**2) @ heights_mv
figure, axes = plt.subplots(3, 2, sharex="col", sharey="row", figsize=(11, 7.7))
figure.subplots_adjust(left=.085, right=.985, bottom=.14, top=.86, hspace=.24, wspace=.1)
figure.suptitle("How overlap changes the uncertainty in a pulse pair", fontsize=16, weight="bold", color="#163452")
for column, (midpoint, gap) in enumerate([(31.15, 4), (85.3, 8)]):
    top, middle, bottom = axes[:, column]
    top.set_title(f"{gap} samples apart", weight="bold")
    top.plot(time_us, measurement_mv, ".-", color="#183859", label="Measured")
    middle.plot(time_us, result.deconvolved.m_as("mV"), ".-", color="#6945ad", label="Direct NN output")
    middle.plot(time_us, target_mv, "--", color="#be4816", label="Target")
    bottom.errorbar(pairs.events.positions[mask] / 2, pairs.events.amplitudes.m_as("mV")[mask], xerr=pairs.timing_radius[mask] / 2, yerr=pairs.height_radius.m_as("mV")[mask], fmt="o", capsize=4, color="#00756b", label="Refined estimate")
    bottom.scatter(result.events.positions / 2, result.events.amplitudes.m_as("mV"), facecolors="none", edgecolors="#6945ad", s=65, label="Original estimate")
    bottom.scatter(centers_us, heights_mv, color="#be4816", marker="x", s=75, linewidths=2, label="Truth", zorder=4)
    for axis in (top, middle, bottom):
        axis.set_xlim(midpoint-9, midpoint+9)
        axis.grid(alpha=.14)
        axis.spines[["top", "right"]].set_visible(False)
    bottom.set_xlabel("Time (µs)")
axes[0, 0].set_ylabel("Input (mV)")
axes[1, 0].set_ylabel("Waveform (mV)")
axes[2, 0].set_ylabel("Height (mV)")
axes[1, 0].legend(frameon=False, loc="upper left", fontsize=8)
figure.legend(*axes[2, 0].get_legend_handles_labels(), loc="lower center", ncols=3, frameon=False)
plt.show()

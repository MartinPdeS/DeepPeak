"""
Read the direct V2 waveform and check resolution
=================================================

Compare the same 200 µs record with Standard and V2. Each network emits
one voltage per input sample. True arrival times are used only to simulate
the input and draw the targets. Event extraction happens after inference.
"""

import matplotlib.pyplot as plt
import numpy as np
import DeepPeak as dp
from TypedUnit import ureg

# %%
# Generate the reference trace
# ------------------------------
# The nominal 2.5 µs Gaussian sigma corresponds to five samples. In a real
# acquisition use :doc:`separate controls <calibrated>` to determine width.
# Even an isolated broad pulse can split if the configured width is too small.
time_us = np.arange(400) / 2
centers_us = [14, 33, 37, 57, 64, 83, 86, 108, 128, 132, 136, 155, 157, 179, 184]
heights_mv = [118, 150, 105, 78, 144, 125, 95, 155, 95, 135, 85, 140, 80, 90, 142]
distance = time_us[:, None] - centers_us
measured = np.exp(-0.5 * (distance / 2.5) ** 2) @ heights_mv
measured += np.random.default_rng(42).normal(0, 5.25, len(time_us))
trace = dp.Trace(signal=measured * ureg.mV, sampling_rate=2 * ureg.MHz)

# %%
# Run both networks without fitting
# -----------------------------------
settings = dict(sigma=2.5 * ureg.us, amplitude=150 * ureg.mV)
standard = dp.models.Waveform(**settings).deconvolve(trace)
v2 = dp.models.WaveformV2(**settings).deconvolve(trace)

figure = plt.figure(figsize=(12, 8), constrained_layout=True)
grid = figure.add_gridspec(4, 3, height_ratios=[1, 1, 1, 1.25])
full = [figure.add_subplot(grid[i, :]) for i in range(3)]
full[0].plot(time_us, measured, color="#183859", lw=1.5)
full[0].fill_between(time_us, measured, color="#b4cfe4", alpha=0.38)
full[0].set_title("Measured input    /    15 simulated pulses at 2 MHz", loc="left", weight="bold")
for axis, result, color in zip(full[1:], [standard, v2], ["#007b79", "#6539b9"]):
    target = np.exp(-0.5 * (distance / (2.5 * result.target_ratio)) ** 2) @ heights_mv
    axis.plot(time_us, result.deconvolved.m_as("mV"), color=color, lw=2, label="CNN output")
    axis.plot(time_us, target, "--", color="#ce5015", lw=1.5, label="Training target")
    axis.set_title(
        f"{result.model.upper()}    /    Target width {result.target_ratio:.0%} of input σ", loc="left", weight="bold"
    )
    axis.legend(frameon=False, loc="upper right", ncols=2, bbox_to_anchor=(1, 1.32))

for axis in full:
    axis.set(ylabel="mV", xlim=(0, 200), ylim=(-15, 230), xticks=np.arange(0, 201, 20))
for column, (start, end, title) in enumerate(
    [(77, 93, "3 µs apart"), (122, 142, "Overlapping triplet"), (149, 163, "2 µs apart")]
):
    for axis in full:
        axis.axvspan(start, end, color="#ede8fb", zorder=-1)
    axis = figure.add_subplot(grid[3, column])
    axis.set_title("V2    /    " + title, loc="left", weight="bold")
    axis.plot(time_us, v2.deconvolved.m_as("mV"), color="#6539b9", lw=2.3)
    axis.plot(
        time_us, np.exp(-0.5 * (distance / (2.5 * v2.target_ratio)) ** 2) @ heights_mv, "--", color="#ce5015", lw=1.5
    )
    axis.set(xlabel="Time (µs)", xlim=(start, end), ylim=(-5, 180))
    if column == 0:
        axis.set_ylabel("mV")
for axis in figure.axes:
    axis.spines[["top", "right"]].set_visible(False)
    axis.grid(axis="y", alpha=0.2)
plt.show()

# %%
# Compare the two ways of reading maxima
# ---------------------------------------
# Interpolation changes the reported height and time of a strict maximum.
# It cannot separate a merged pair. The waveform above stays unchanged.
sampled = v2.detect(interpolate=False)
refined = v2.events
print("Sampled heights (mV)", sampled.amplitudes.m_as("mV").round(1))
print("Interpolated heights (mV)", refined.amplitudes.m_as("mV").round(1))
print("Arrival times (µs)", refined.times.m_as("us").round(2))

"""
Sharpen an overlapping waveform with a pretrained CNN
=====================================================

Recover a waveform directly from a noisy 200 µs record. The CNN produces
one amplitude per sample. No event detection, peak fitting or waveform
synthesis from predicted events is involved.
"""

# %%
# Simulate a trace at 2 MHz
# -------------------------
# Fifteen Gaussian pulses of sigma 2.5 µs overlap in several groups.
# Their heights range from 78 to 155 mV. Add independent Gaussian noise
# with a standard deviation of 5.25 mV per sample.
import matplotlib.pyplot as plt
import numpy as np
import DeepPeak as dp
from TypedUnit import ureg

samples = np.arange(400)
time_us = samples / 2
centers_us = np.array([14, 33, 37, 57, 64, 83, 86, 108, 128, 132, 136, 155, 157, 179, 184])
heights_mv = np.array([118, 150, 105, 78, 144, 125, 95, 155, 95, 135, 85, 140, 80, 90, 142])
distance_us = time_us[:, None] - centers_us
noisy_mv = np.exp(-0.5 * (distance_us / 2.5) ** 2) @ heights_mv
noisy_mv += np.random.default_rng(42).normal(0, 5.25, samples.size)
trace = dp.Trace(signal=noisy_mv * ureg.mV, sampling_rate=2 * ureg.MHz)

# %%
# Run the network on the entire record
# -------------------------------------
# The reference amplitude sets the gain. Here the measured sigma spans
# exactly five samples, so the integer CNN runs on the original sample grid.
output = dp.deconvolve_waveform(trace=trace, amplitude=150 * ureg.mV, sigma=2.5 * ureg.us)
output_mv = output.m_as("mV")

# %%
# Test the result against the desired waveform
# --------------------------------------------
# Only the comparison uses the true pulse parameters. The target narrows
# each pulse to 30% of its original width while preserving its height.
target_mv = np.exp(-0.5 * (distance_us / 0.75) ** 2) @ heights_mv
print("Waveform RMSE (mV)", np.sqrt(np.mean((output_mv - target_mv) ** 2)).round(2))

figure = plt.figure(figsize=(12, 8), layout="constrained")
grid = figure.add_gridspec(3, 3, height_ratios=[1, 1, 1.15])
measured = figure.add_subplot(grid[0, :])
predicted = figure.add_subplot(grid[1, :], sharex=measured)
measured.plot(time_us, noisy_mv, color="#17283e", linewidth=1.6)
measured.fill_between(time_us, noisy_mv, color="#94abc2", alpha=0.22)
measured.set_title("Noisy input   /   15 simulated pulses", loc="left", weight="bold")
predicted.set_title("Direct CNN output   /   One voltage per sample", loc="left", weight="bold")
for axis in [measured, predicted]:
    axis.set(xlim=(0, 200), ylim=(-15, 235), ylabel="Voltage (mV)", xticks=np.arange(0, 201, 20))
windows = [(26, 44, "4 µs apart"), (122, 142, "Three overlapping pulses"), (149, 163, "2 µs apart")]
details = []
for column, (start, stop, title) in enumerate(windows):
    for axis in (measured, predicted):
        axis.axvspan(start, stop, color="#eae6fa", zorder=-1)
    detail = figure.add_subplot(grid[2, column])
    details.append(detail)
    detail.set(xlim=(start, stop), ylim=(-10, 185), xlabel="Time (µs)")
    detail.set_title(title, loc="left", weight="bold")
details[0].set_ylabel("Voltage (mV)")
for axis in [predicted, *details]:
    axis.plot(time_us, output_mv, color="#6936c8", linewidth=2.3, label="CNN output")
    axis.plot(time_us, target_mv, color="#d04a13", linewidth=1.6, linestyle="--", label="Target")
for axis in figure.axes:
    axis.spines[["top", "right"]].set_visible(False)
    axis.grid(axis="y", alpha=0.2)
predicted.legend(frameon=False, loc="upper right", ncols=2)
predicted.set_xlabel("Time (µs)")
plt.show()

# %%
# The pair at 33 and 37 µs separates cleanly. The closest pair at
# 155 and 157 µs merges into one broad response. Low error across an
# entire trace can conceal a missed peak. See :doc:`/waveform` for
# resolution tests and the fixed-latency FPGA interface.

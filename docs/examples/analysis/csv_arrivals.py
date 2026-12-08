"""
Measure arrival times in a CSV trace
====================================

A detector returns sample indices. Convert them to acquisition times after
processing a two-header-row CSV, including the instrument's time offset.
"""

# %%
# Create a small instrument-style export
# --------------------------------------
# The first sample was acquired at 10 ms. Samples are spaced by 0.05 ms.
# The two simulated pulses sit on a constant 2 V offset.
from pathlib import Path
from tempfile import TemporaryDirectory
import matplotlib.pyplot as plt
import numpy as np
from DeepPeak.io import CsvTrace

samples = np.arange(201)
time_ms = 10 + samples * 0.05
voltage = np.full(samples.size, 2.0)
for center in (60, 140):
    voltage += np.exp(-0.5 * ((samples - center) / 4) ** 2)

with TemporaryDirectory() as directory:
    path = Path(directory) / "acquisition.csv"
    np.savetxt(path, np.column_stack((time_ms, voltage)), delimiter=",",
               header="Time,Channel A\n(ms),(V)", comments="")
    acquisition = CsvTrace(path)

# %%
# Process the signal and locate each local maximum
# ------------------------------------------------
# Remove the DC component, then filter the processed samples at 2 kHz.
# Width is measured at half prominence and reported in samples.
acquisition.remove_dc()
acquisition.low_pass_filter(bandlimit=2_000)
peaks = acquisition.find_peaks(prominence=0.5, rel_height=0.5)
trace = acquisition.to_trace()
arrival_ms = 1_000 * trace.coordinates(peaks.peak_indices)
print("Sample indices:", peaks.peak_indices)
print("Arrival times (ms):", arrival_ms)
print("Widths (samples):", peaks.width_samples.round(2))

# %%
# Read the instrument clock
# -------------------------
# Samples 60 and 140 occur at 13 and 17 ms. Their separation is 4 ms.
# Multiplying the indices by the sampling interval alone would omit the
# initial 10 ms.
fig, ax = plt.subplots(figsize=(8, 3.5), layout="constrained")
ax.plot(time_ms, acquisition.y_raw, color="0.6", label="Raw")
ax.plot(1_000 * trace.x_values, trace.signal, label="Processed")
ax.scatter(arrival_ms, peaks.peak_values, color="C1", label="Detected peaks", zorder=3)
ax.set(xlabel="Acquisition time (ms)", ylabel="Signal (V)")
ax.legend()
plt.show()

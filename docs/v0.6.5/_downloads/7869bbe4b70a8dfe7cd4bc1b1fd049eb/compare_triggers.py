"""
Choose a trigger on a drifting baseline
=======================================

Two identical pulses land on different baseline levels. Which pulses does a
height trigger detect, and when would a prominence trigger be more useful?
"""

# %%
# Construct two known events
# --------------------------
# The baseline rises by 0.6 V between the pulses. Each pulse adds 0.55 V.
import matplotlib.pyplot as plt
import numpy as np
from DeepPeak import HeightPeakTrigger, ProminencePeakTrigger, detect_peaks

samples = np.arange(240)
baseline = np.interp(samples, [0, 80, 150, 239], [0, 0, 0.6, 0.6])
signal = baseline.copy()
for center in (45, 185):
    signal += 0.55 * np.exp(-0.5 * ((samples - center) / 5) ** 2)

# %%
# Apply both triggers to the same samples
# ---------------------------------------
# Height uses a fixed level in volts. Prominence measures how far a peak
# rises above its local surroundings within the search window.
height = detect_peaks(signal, trigger=HeightPeakTrigger(height=0.8))
prominence = detect_peaks(signal, trigger=ProminencePeakTrigger(min_prominence=0.4, wlen=24))
print("Height indices:", height.peak_indices)
print("Prominence indices:", prominence.peak_indices)

# %%
# Interpret the selected peaks
# ----------------------------
# The first pulse tops out at 0.55 V and the second at 1.15 V. Only the
# second crosses 0.8 V. Both clear the 0.4 V local prominence requirement.
fig, ax = plt.subplots(figsize=(8, 3.5), layout="constrained")
ax.plot(samples, signal, color="0.2", label="Observed trace")
ax.axhline(0.8, color="C1", linestyle="--", label="Height threshold")
ax.scatter(prominence.peak_indices, prominence.peak_values, s=90, facecolors="none",
           edgecolors="C0", label="Prominence trigger", zorder=3)
ax.scatter(height.peak_indices, height.peak_values, marker="x", color="C1", label="Height trigger", zorder=4)
ax.set(xlabel="Sample index", ylabel="Signal (V)")
ax.legend()
plt.show()

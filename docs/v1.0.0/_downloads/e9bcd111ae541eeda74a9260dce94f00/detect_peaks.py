"""
Detect events in one measured trace
===================================

Locate peaks that cross an absolute signal threshold.
"""

import matplotlib.pyplot as plt
from DeepPeak import HeightPeakTrigger, detect_peaks

samples = [0.0, 0.2, 1.4, 0.1, 0.0]
threshold = 1.0
result = detect_peaks(samples, trigger=HeightPeakTrigger(height=threshold))
print(result.peak_indices)  # [2]
print(result.peak_values)  # [1.4]

# %%
# Compare the peak with the threshold
# -----------------------------------
figure, axis = plt.subplots(figsize=(7, 3.2), layout="constrained")
axis.plot(samples, "o-", color="#563aae", label="Input")
axis.axhline(threshold, linestyle="--", color="0.4", label="Threshold")
axis.scatter(
    result.peak_indices,
    result.peak_values,
    color="#c11e54",
    s=70,
    zorder=3,
    label="Detected peak",
)
axis.set(
    xlabel="Sample index",
    ylabel="Amplitude (arbitrary units)",
    xticks=range(len(samples)),
    ylim=(-0.1, 1.7),
)
axis.legend()
plt.show()

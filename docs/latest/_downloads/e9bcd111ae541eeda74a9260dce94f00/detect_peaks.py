"""
Detect events in one measured trace
===================================

Locate peaks that cross an absolute signal threshold.
"""

from DeepPeak import HeightPeakTrigger, detect_peaks

samples = [0.0, 0.2, 1.4, 0.1, 0.0]
result = detect_peaks(samples, trigger=HeightPeakTrigger(height=1.0))
print(result.peak_indices)  # [2]
print(result.peak_values)   # [1.4]

"""
Extract a library of pulse shapes
=================================

Compare normalized windows before smoothing and aligning them. The default
input is a synthetic trace with different rise and fall times. To analyze
a recording, set the CSV path below to a local measurement.
"""

# %%
# Select the input
# ----------------
# Simulated amplitudes are in arbitrary units and widths are in samples.
# Each event has a slightly different trailing edge.
import numpy as np
from DeepPeak.analysis import PulseShapeAnalyzer
from DeepPeak.io import CsvTrace

csv_path = None
if csv_path is None:
    rng = np.random.default_rng(42)
    samples = np.arange(12000)
    signal = rng.normal(0, 0.008, samples.size)
    for center in range(300, samples.size, 600):
        sigma = np.where(samples < center, 18, rng.uniform(24, 42))
        signal += rng.uniform(0.7, 1.2) * np.exp(
            -0.5 * ((samples - center) / sigma) ** 2
        )
    analyzer = PulseShapeAnalyzer(signal)
else:
    trace = CsvTrace(csv_path, n_rows=300_000)
    analyzer = PulseShapeAnalyzer.from_trace(trace, use_processed=True)

# %%
# Inspect normalized pulse windows
# --------------------------------
# Select prominent pulses at least ten samples wide. Adjust the prominence
# and window lengths to your instrument when using a CSV file.
analyzer.detect_peaks("15sigma", distance=10).select_peaks(
    min_width_samples=10
).extract_windows(left_samples=200, right_samples=200)
figure = analyzer.plot_pulses(normalize=True)
figure.axes[0].set_ylabel("Normalized amplitude")

# %%
# Compare the aligned kernels
# ---------------------------
# Each accepted window is smoothed and centered on its maximum.
# To keep the library for later use, supply a local .npy filename
# as the save_path argument.
library = analyzer.extract_kernel_library(
    smooth_sigma=5.0,
    baseline_samples=20,
    max_kernels=40,
    random_selection=False,
    taper_fraction=0.1,
    reject_saturated=True,
    recenter="max",
    plot=True,
)
print("Kernel library shape", library.shape)

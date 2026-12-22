"""Generate the landing figure from a fixed benchmark trace."""

import matplotlib.pyplot as plt
import numpy as np
from DeepPeak import Detector, HybridDetector
from DeepPeak.benchmarking import make_benchmark_dataset, classical_detector

case = next(
    case for case in make_benchmark_dataset(traces_per_level=24) if case.scenario == "overlap" and case.level == 1
)
events = HybridDetector(locator=Detector.from_pretrained()).detect(case.signal)
indices = classical_detector()(case.signal)
grid = np.arange(len(case.signal))
reconstructed = events.reconstruct()
figure, axes = plt.subplots(3, 1, figsize=(10, 5.6), sharex=True, height_ratios=[2, 2, 1], layout="constrained")
for axis in axes[:2]:
    axis.plot(grid, case.signal, color="#667589", lw=1.5, label="Observed")
    axis.scatter(
        case.peak_indices, case.peak_amplitudes, s=43, marker="x", c="#172434", label="True components", zorder=4
    )
axes[0].scatter(indices, case.signal[indices], color="#d35819", s=65, facecolors="none", label="Classical peaks")
axes[1].plot(grid, reconstructed, color="#007e81", lw=2, label="Hybrid fit")
for index, (center, height, width) in enumerate(zip(events.positions, events.amplitudes, events.widths)):
    axes[1].plot(
        grid,
        height * np.exp(-0.5 * ((grid - center) / width) ** 2),
        color="#4166be",
        ls="--",
        label="Estimated pulses" if index == 0 else None,
    )
axes[2].plot(grid, case.signal - reconstructed, color="#007e81")
axes[2].axhline(0, color="0.5", lw=0.8)
for axis in axes:
    axis.spines[["top", "right"]].set_visible(False)
    axis.grid(alpha=0.12)
for axis in axes[:2]:
    axis.legend(loc="center left", bbox_to_anchor=(1, 0.5), frameon=False)
    axis.set_ylabel("Amplitude")
axes[2].set(xlabel="Sample", ylabel="Residual", xlim=(case.peak_indices.min() - 22, case.peak_indices.max() + 22))
figure.suptitle("Overlapping Gaussian pulses  ·  11 samples apart  ·  σ = 5 samples")
figure.savefig("docs/images/overlap-comparison.svg")
print("True, classical, hybrid", len(case.peak_indices), len(indices), len(events.positions))

"""
Amplitude Retrieval for Overlapping Pulses
==========================================

This example demonstrates the use of the NonMaximumSuppression class to detect
Gaussian pulses in a one-dimensional signal. It generates a synthetic dataset
of Gaussian pulses, applies the non-maximum suppression algorithm, and plots
the results.
"""

import matplotlib.pyplot as plt
import numpy as np
from DeepPeak.detection import NonMaximumSuppression
from DeepPeak.detection import ClosedFormSolver
from DeepPeak.generation import SignalGenerator
from DeepPeak import Gaussian, UniformCount

NUM_PEAKS = 4
SEQUENCE_LENGTH = 400
NSAMPLES = 4
gaussian_width = 6.0

pulse_kernel = Gaussian(
    amplitude=(50, 100),  # Amplitude range
    position=(0.1 * SEQUENCE_LENGTH, 0.9 * SEQUENCE_LENGTH),  # Peak position range
    width=gaussian_width,  # Width range
)

generator = SignalGenerator(sequence_length=SEQUENCE_LENGTH)

dataset = generator.generate(
    n_samples=NSAMPLES,
    seed=42,
    kernel=pulse_kernel,
    peak_count=UniformCount(bounds=(NUM_PEAKS, NUM_PEAKS)),
    noise_std=0.3,  # Add some noise
    categorical_peak_count=False,
)

# %%
dataset.plot(reference_pulse_trace=dataset.clean_signals)

# %%
# Configure and run the detector
peak_locator = NonMaximumSuppression(
    gaussian_sigma=gaussian_width,
    threshold="auto",
    maximum_number_of_pulses=NUM_PEAKS,
    kernel_truncation_radius_in_sigmas=3,
)

batched_peak_detector = peak_locator.run_batch(
    time_samples=dataset.x_values, signal=dataset.signals
)

# %%
batched_peak_detector.plot()


# %%
# Solve for amplitudes
solver = ClosedFormSolver(sigma=dataset.widths.mean().squeeze())

result = solver.run_batch(
    centers=batched_peak_detector.peak_times,
    center_samples=batched_peak_detector.peak_amplitude_raw,
)

# %%
# Compare events by time
# ----------------------
# The generator draws events in random order. Plot each height at its own
# center so that a missed peak does not shift the remaining comparisons.
figure, axes = plt.subplots(
    2, 2, figsize=(9, 5), sharex=True, sharey=True, layout="constrained"
)
for row, axis in enumerate(axes.flat):
    detected = np.isfinite(batched_peak_detector.peak_times[row])
    axis.plot(dataset.x_values, dataset.signals[row], color="0.75", label="Signal")
    axis.scatter(
        dataset.positions[row],
        dataset.amplitudes[row],
        facecolors="none",
        edgecolors="#563aae",
        s=85,
        label="True",
    )
    axis.scatter(
        batched_peak_detector.peak_times[row, detected],
        result.amplitudes[row, detected],
        color="#c11e54",
        marker="x",
        label="Recovered",
    )
    axis.set_title(f"Trace {row + 1}")
axes[0, 0].legend(loc="upper left", ncols=3, fontsize=8)
axes[0, 0].set_ylim(-5, 135)
figure.supxlabel("Sample index")
figure.supylabel("Amplitude (arbitrary units)")
plt.show()

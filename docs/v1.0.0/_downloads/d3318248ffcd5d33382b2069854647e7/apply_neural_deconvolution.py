"""
Deconvolve two pulses with a pretrained neural network
======================================================

The homepage shows one maximum made from two pulses. Can a neural network
recover their arrival times and heights without knowing either center?
Run the bundled unrolled network on a CPU with the base DeepPeak install.
This example disables fitting so you can inspect the network's own estimates.
"""

# %%
# Make the homepage signal
# ------------------------
# At 2 MHz the centers are 4 µs apart. The detector will see only the
# summed voltage, the sampling rate and a reference pulse shape.
import matplotlib.pyplot as plt
import numpy as np
import DeepPeak as dp
from TypedUnit import ureg

samples = np.arange(90)
centers = np.array([40, 48])
heights = np.array([1.0, 0.6])
components = heights * np.exp(-0.5 * ((samples[:, None] - centers) / 6) ** 2)
voltage = components.sum(axis=1)
trace = dp.Trace(signal=voltage * ureg.V, sampling_rate=2 * ureg.MHz)

# %%
# Run neural deconvolution
# ------------------------
# A reference width of 3 µs corresponds to six samples. The 1 V scale
# sets the input normalization. The number of events is unknown.
kernel = dp.kernels.Gaussian(sigma=3 * ureg.us, amplitude=1 * ureg.V)
detector = dp.detectors.NeuralDeconvolution(
    model="unrolled", kernel=kernel, refine=False
)
events = trace.detect(detector)
print("NN arrival times (µs)", events.times.m_as("us").round(2))
print("NN amplitudes (V)", events.amplitudes.m_as("V").round(3))

# %%
# Compare the inferred pulses with the hidden components
# ------------------------------------------------------
# Each colored curve uses the center, height and width returned by the
# network. The crosses show the true component peaks. The dashed sum
# lets you check how well these predictions explain the input.
figure, axis = plt.subplots(figsize=(8, 4), layout="constrained")
time_us = trace.time.m_as("us")
axis.plot(time_us, voltage, color="#202038", linewidth=2.4, label="Input")
for index, (center, height, width) in enumerate(
    zip(events.positions, events.amplitudes.m_as("V"), events.widths)
):
    pulse = height * np.exp(-0.5 * ((samples - center) / width) ** 2)
    color = ("#703ad2", "#cf4529")[index % 2]
    axis.fill_between(time_us, pulse, alpha=0.13, color=color)
    axis.plot(time_us, pulse, color=color, linewidth=2, label=f"NN pulse {index + 1}")
axis.plot(time_us, events.reconstruct(), "--", color="#007d78", label="NN sum")
axis.scatter(
    centers / 2, heights, marker="x", s=70, color="black", label="True peaks", zorder=5
)
axis.set(xlabel="Time (µs)", ylabel="Voltage (V)", xlim=(8, 37), ylim=(0, 1.5))
axis.legend(ncols=2, frameon=False)
plt.show()

# %%
# The targets are 20 and 24 µs, with heights 1.0 and 0.6 V. Even on
# this noiseless example the network underestimates both heights. Direct
# inference skips the ambiguity check. For a noisy trace, see
# :doc:`neural proposals followed by a Gaussian fit <recover_doublet>`.

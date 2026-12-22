"""
Recover two arrivals under one maximum
=======================================

Estimate both centers and heights from a noisy trace. Only the pulse
width and amplitude scale are supplied to the neural detector.
"""

import matplotlib.pyplot as plt
import numpy as np
import DeepPeak as dp
from TypedUnit import ureg

samples = np.arange(128)
centers = np.array([60, 68])
heights_mv = np.array([150, 105])
shapes = np.exp(-0.5 * ((samples[:, None] - centers) / 5) ** 2)
voltage_mv = shapes @ heights_mv + np.random.default_rng(42).normal(
    0, 5.25, samples.size
)
trace = dp.Trace(signal=voltage_mv * ureg.mV, sampling_rate=2 * ureg.MHz)
kernel = dp.kernels.Gaussian(sigma=2.5 * ureg.us, amplitude=150 * ureg.mV)
events = trace.detect(dp.detectors.NeuralDeconvolution(model="unrolled", kernel=kernel))
print("Arrival times (µs)", events.times.m_as("us").round(2))
print("Heights (mV)", events.amplitudes.m_as("mV").round(1))
print("Ambiguous events", events.ambiguous)

# %%
# Check the component heights
# ---------------------------
# Each cross marks a simulated component peak. Compare these with the
# fitted heights, which can be much smaller than the measured sum.
figure, axis = plt.subplots(figsize=(7, 3.6), layout="constrained")
axis.plot(samples / 2, voltage_mv, color="0.6", label="Measured sum")
for index, (position, height, width) in enumerate(
    zip(events.positions, events.amplitudes.m_as("mV"), events.widths)
):
    component = height * np.exp(-0.5 * ((samples - position) / width) ** 2)
    axis.plot(samples / 2, component, linewidth=2, label=f"Fit {index + 1}")
axis.scatter(
    centers / 2,
    heights_mv,
    color="#c11e54",
    marker="x",
    s=70,
    label="True peaks",
    zorder=3,
)
axis.set(xlim=(20, 45), xlabel="Time (µs)", ylabel="Voltage (mV)")
axis.legend()
plt.show()

# %%
# The targets are 30 and 34 µs. An ambiguity flag means a simpler
# explanation or a poorly constrained fit deserves a closer look.

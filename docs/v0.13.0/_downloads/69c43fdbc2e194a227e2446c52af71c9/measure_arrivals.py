"""
Measure pulse arrival times
===========================

How do sample indices become times? Simulate two Gaussian pulses on a
20 MHz grid and locate them with a 40 mV prominence threshold.
"""

import matplotlib.pyplot as plt
import numpy as np
import DeepPeak as dp
from TypedUnit import ureg

samples = np.arange(160)
heights_mv = np.array([140, 80])
centers = np.array([42, 102])
shapes = np.exp(-0.5 * ((samples[:, None] - centers) / 7) ** 2)
trace = dp.Trace(signal=(shapes @ heights_mv) * ureg.mV, sampling_rate=20 * ureg.MHz)
detector = dp.detectors.Prominence(prominence=40 * ureg.mV)
events = trace.detect(detector)
print("Detected sample indices", events.indices)
print("Arrival times in µs", events.times.m_as("us"))

# %%
# Inspect the measurement
# -----------------------
# The sampling interval is 0.05 µs. The detected indices 42 and 102
# correspond to 2.1 and 5.1 µs. Each marker reports the observed voltage
# at the nearest sample.
figure, axis = plt.subplots(figsize=(7, 3.5), layout="constrained")
axis.plot(trace.time.m_as("us"), trace.values.m_as("mV"), color="#563aae", linewidth=2)
axis.scatter(events.times.m_as("us"), events.observed_values.m_as("mV"), color="#c11e54", zorder=3)
for time, voltage in zip(events.times.m_as("us"), events.observed_values.m_as("mV")):
    axis.annotate(f"{time:.1f} µs", (time, voltage), xytext=(10, 4), textcoords="offset points")
axis.set(xlabel="Time (µs)", ylabel="Voltage (mV)", ylim=(-5, 165))
plt.show()

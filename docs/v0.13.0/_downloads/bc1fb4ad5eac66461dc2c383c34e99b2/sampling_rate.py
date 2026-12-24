"""
Sample the same pulse at three rates
====================================

A 100 mV pulse arrives at 5.25 µs. Its Gaussian standard deviation is
0.45 µs. How much height is lost when the peak falls between ADC ticks?
"""

import matplotlib.pyplot as plt
import numpy as np
import DeepPeak as dp
from TypedUnit import ureg

center_us = 5.25
sigma_us = 0.45
time_us = np.linspace(3, 7, 401)
figure, axis = plt.subplots(figsize=(7, 3.6), layout="constrained")
axis.plot(
    time_us,
    100 * np.exp(-0.5 * ((time_us - center_us) / sigma_us) ** 2),
    color="0.35",
    label="Continuous pulse",
)

# %%
# Locate the highest sample
# -------------------------
# Hold the physical waveform and the 20 mV prominence threshold fixed.
# The same width occupies more samples as the clock rate increases.
for rate_mhz, marker, color in zip(
    [1, 2, 8], ["s", "o", "x"], ["#c11e54", "#563aae", "#007d78"]
):
    samples_us = np.arange(10 * rate_mhz) / rate_mhz
    voltage_mv = 100 * np.exp(-0.5 * ((samples_us - center_us) / sigma_us) ** 2)
    trace = dp.Trace(signal=voltage_mv * ureg.mV, sampling_rate=rate_mhz * ureg.MHz)
    events = trace.detect(dp.detectors.Prominence(prominence=20 * ureg.mV))
    print(
        rate_mhz,
        "MHz, measured height (mV)",
        events.observed_values.m_as("mV").round(2),
    )
    axis.plot(
        samples_us,
        voltage_mv,
        marker=marker,
        color=color,
        linestyle="none",
        markersize=10 - rate_mhz / 2,
        label=f"{rate_mhz} MHz",
    )

axis.set(xlabel="Time (µs)", ylabel="Voltage (mV)", xlim=(3, 7))
axis.legend()
plt.show()

# %%
# Here the 1 and 2 MHz grids both miss the center by 0.25 µs. The 8 MHz
# grid lands on it exactly. Change the arrival time to test another phase.

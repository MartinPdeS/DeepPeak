"""
Train on a stable asymmetric instrument response
====================================================

An instrument measures positive pulses at 2 MHz. The rising and falling
sides have Gaussian widths of 2 and 3.25 µs. A separate control acquisition
supplies the pulse shape, reference height, noise spectrum and pedestal.
The unknown measurement contains two doublets and an isolated event.
"""

import matplotlib.pyplot as plt
import numpy as np
from TypedUnit import ureg
import DeepPeak as dp

# %%
# Measure the response on independent controls
# ---------------------------------------------
# Random fractional arrival times sample different phases of the ADC clock.
# In the lab replace this synthetic control trace with isolated pulses.
controls = np.random.default_rng(954838)
offset = np.arange(12800) % 100 - 50 - np.repeat(controls.uniform(-0.5, 0.5, 128), 100)
pulse = np.exp(-0.5 * (offset / np.where(offset < 0, 4, 6.5))**2)
voltage_mv = 3 + np.repeat(controls.uniform(90, 160, 128), 100) * pulse + controls.normal(0, 3, len(offset))
calibration_trace = dp.Trace(signal=voltage_mv * ureg.mV, sampling_rate=2 * ureg.MHz)
instrument = dp.Instrument.from_trace(trace=calibration_trace)
model = instrument.train(n_signals=262144)
print("Calibration width (samples)", model.sigma)
print("Noise RMS (mV)", 1000 * model.noise_std)

# %%
# Process a separate measurement
# ------------------------------
# The direct neural waveform is available before fitting any events.
# For a split Gaussian the Gaussian alignment center occurs after the mode.
# The dashed reference uses the 1.415 sample offset from a noiseless fit
# of this known synthetic shape, solely for scoring.
time_us = np.arange(320) / 2
modes_us = np.array([18.2, 60.1, 63.1, 114.2, 118.2])
heights_mv = np.array([120, 115, 150, 155, 80])
delta = time_us[:, None] - modes_us
clean_mv = np.exp(-0.5 * (delta / np.where(delta < 0, 2, 3.25))**2) @ heights_mv
measured_mv = 3 + clean_mv + np.random.default_rng(49253).normal(0, 3, len(time_us))
trace = dp.Trace(signal=measured_mv * ureg.mV, sampling_rate=2 * ureg.MHz)
result = model.deconvolve(trace)
waveform_mv = result.deconvolved.m_as("mV")
events = result.events
print("Fitted arrival times (µs)", events.positions / 2)
print("Timing standard errors (µs)", result.timing_uncertainty / 2)
print("Fitted heights (mV)", events.amplitudes.m_as("mV"))
print("Height standard errors (mV)", events.uncertainty.m_as("mV"))

# %%
# Inspect the waveform and the event fit separately
# --------------------------------------------------
# The error bars in the last panel condition on the selected event count
# and fixed response. They exclude errors in the calibration itself.
centers_us = modes_us + 1.415 / 2
target_mv = np.exp(-0.5 * ((time_us[:, None] - centers_us) / (0.26 * model.sigma / 2))**2) @ heights_mv
figure, axes = plt.subplots(3, 1, figsize=(11, 6.8), sharex=True, layout="constrained")
figure.suptitle("Overlapping asymmetric pulses   /   2 MHz", fontsize=16, weight="bold", color="#163452")
axes[0].plot(time_us, measured_mv, color="#183859", label="Measurement")
axes[0].plot(time_us, result.reconvolved.m_as("mV"), "--", color="#078577", label="Reconstruction")
axes[1].plot(time_us, waveform_mv, color="#6836ad", lw=1.8, label="Neural waveform")
axes[1].plot(time_us, target_mv, "--", color="#d35a24", label="Target")
axes[2].errorbar(events.positions/2, events.amplitudes.m_as("mV"), xerr=result.timing_uncertainty/2, yerr=events.uncertainty.m_as("mV"), fmt="o", capsize=4, color="#00756b", label="Joint fit ±1 SE")
axes[2].scatter(centers_us, heights_mv, color="#d35a24", marker="x", s=70, label="Truth", zorder=5)
axes[2].set(xlabel="Time (µs)", ylim=(0, 185))
for axis, label in zip(axes, ("Input", "Waveform", "Height")):
    axis.set(xlim=(0, 160), ylabel=f"{label} (mV)")
    axis.grid(alpha=.14)
    axis.spines[["top", "right"]].set_visible(False)
    axis.legend(loc="center left", bbox_to_anchor=(1, 0.5), frameon=False)
plt.show()

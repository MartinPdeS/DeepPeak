"""
Inspect the literal neural waveform on a long trace
===================================================

Compare a network output with known sharpened pulses and inspect a signed
residual. The reference height is 100 mV at 2 MHz.
"""

import matplotlib.pyplot as plt
import numpy as np
import DeepPeak as dp
from TypedUnit import ureg

samples = np.arange(384)
times = [35, 76, 82, 130, 138, 181, 185, 238, 245, 251, 297, 330, 340]
heights = [0.8, 1, 0.7, 0.95, 0.6, 1, 0.5, 0.5, 0.85, 0.7, 0.7, 0.8, 0.55]
distance = (samples[:, None] - times) / 5
measured = np.exp(-0.5 * distance**2) @ heights + np.random.default_rng(731).normal(0, 0.035, len(samples))
target = np.exp(-0.5 * (distance / 0.26) ** 2) @ heights
reference = 100 * ureg.mV
trace = dp.Trace(signal=measured * reference, sampling_rate=2 * ureg.MHz)
model = dp.models.Scientific(response="gaussian", noise_std=3.5 * ureg.mV, amplitude=reference, sigma=2.5 * ureg.us)
result = model.deconvolve(trace)
result.plot_inspection(target=target * reference, time_unit=ureg.us, signal_unit=ureg.mV)
plt.show()

# %%
# Enlarge one crowded region
# --------------------------
# Use interactive=True on a GUI backend for a draggable sample range.
# A small reconvolution residual can coexist with errors in the recovered
# heights or event count.
result.plot_inspection(start=148, stop=277, target=target * reference, time_unit=ureg.us, signal_unit=ureg.mV)
plt.show()

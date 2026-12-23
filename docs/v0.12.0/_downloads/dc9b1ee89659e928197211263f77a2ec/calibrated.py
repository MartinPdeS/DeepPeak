"""
Calibrate on independent references and inspect uncertainty
============================================================

Use separate isolated pulses to choose a width, reference amplitude and
constant pedestal. The simulated test trace does not enter calibration.
"""

import matplotlib.pyplot as plt
import numpy as np
import DeepPeak as dp
from TypedUnit import ureg

rng = np.random.default_rng(2991)
samples = np.arange(128)
centers = rng.uniform(55, 74, (32, 1))
height_mv = rng.uniform(90, 160, (32, 1))
controls = 8 + height_mv * np.exp(-0.5 * ((samples - centers) / 5.7)**2)
controls += rng.normal(0, 2, controls.shape)
calibration = dp.Calibration.from_pulses(signals=controls * ureg.mV, sampling_rate=2 * ureg.MHz)
print("Median width in samples", calibration.sigma)
calibration.plot()
plt.show()

# %%
# Apply the frozen calibration
# -----------------------------
# The learned band estimates the 90th percentile of absolute waveform
# error under simulation. It is not a confidence interval for event times.
signal = np.exp(-0.5 * ((samples[:, None] - [42, 52, 86, 91]) / 5.7)**2) @ [125, 102, 120, 98]
trace = dp.Trace(signal=(8 + signal + rng.normal(0, 2, len(samples))) * ureg.mV, sampling_rate=2 * ureg.MHz)
model = dp.models.Waveform.from_calibration(calibration=calibration)
result = model.deconvolve(trace)
result.plot(show_uncertainty=True)
print(result.diagnostics)
print(result.detect(threshold=30 * ureg.mV).times.m_as("us"))
plt.show()

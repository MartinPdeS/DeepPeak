"""Sharpen a noisy Gaussian doublet at two million samples per second."""

import matplotlib.pyplot as plt
import numpy as np
import DeepPeak as dp
from TypedUnit import ureg

samples = np.arange(128)
pulses = np.exp(-0.5 * ((samples[:, None] - [54, 62]) / 5)**2)
signal = pulses @ [150, 100] + np.random.default_rng(42).normal(0, 3, 128)
trace = dp.Trace(signal=signal * ureg.mV, sampling_rate=2 * ureg.MHz)

model = dp.models.Waveform(sigma=2.5 * ureg.us, amplitude=150 * ureg.mV)
result = model.deconvolve(trace)
print(result.deconvolved.m_as("mV"))
result.plot(show_uncertainty=True)
plt.show()

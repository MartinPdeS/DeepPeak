"""
Simulate ringing, pink noise and ADC clipping
=============================================

Compare the pre-electronics truth to a quantized acquisition. The
asymmetric response is a domain-shift test for Gaussian models.
"""

import matplotlib.pyplot as plt
import numpy as np
import DeepPeak as dp
from TypedUnit import ureg

setup = dp.Simulation(
    sampling_rate=20 * ureg.MHz,
    duration=30 * ureg.us,
    pulse=dp.pulses.ExGaussian(sigma=250 * ureg.ns, amplitude=100 * ureg.mV),
    events=dp.events.Poisson(rate=500 * ureg.kHz),
    noise=[dp.noise.Ringing(), dp.noise.White(std=2 * ureg.mV), dp.noise.Pink(), dp.noise.BaselineDrift()],
    adc=dp.ADC(bits=12, voltage_range=(-50 * ureg.mV, 145 * ureg.mV)),
    seed=418,
)
dataset = setup.generate(size=10)
time_us = np.arange(dataset.signals.shape[1]) / 20
figure, axis = plt.subplots(figsize=(10, 3.5), constrained_layout=True)
axis.plot(time_us, dataset.clean_signals[0] * 1000, "--", label="Before electronics")
axis.plot(time_us, dataset.signals[0] * 1000, label="ADC")
axis.set(xlabel="Time (µs)", ylabel="Voltage (mV)")
axis.legend()
plt.show()

"""
Select a streaming model from a reference trace
===============================================

Use a separate recording of isolated pulses to choose a fixed hardware
configuration. Resource limits count constant products before mapping.
"""

import matplotlib.pyplot as plt
import numpy as np
from TypedUnit import ureg
import DeepPeak as dp

samples = np.arange(2400)
reference_mv = 6 + 100 * np.exp(-0.5 * ((samples % 100 - 50) / 5) ** 2)
noise_mv = np.random.default_rng(14).normal(0, 3.5, len(samples))
controls = dp.Trace(signal=(reference_mv + noise_mv) * ureg.mV, sampling_rate=2 * ureg.MHz)
calibration = dp.Calibration.from_trace(trace=controls)
print("Median width and standard error in samples", calibration.sigma, calibration.sigma_uncertainty)
calibration.plot()
plt.show()

# %%
# Select using a small validation set
# -----------------------------------
# Increase the number of trials for deployment. Verify the chosen core
# with fresh controls and the target device's timing tools.
limits = dp.fpga.Constraints(clock_frequency=125 * ureg.MHz, max_latency=100, max_multipliers=500, input_bits=16)
study = dp.Optimizer(calibration=calibration, constraints=limits).run(trials=32)
core = study.best_model.to_fpga()
print(core.report())
study.plot_pareto()
study.plot_resolution()
study.plot_robustness()
plt.show()

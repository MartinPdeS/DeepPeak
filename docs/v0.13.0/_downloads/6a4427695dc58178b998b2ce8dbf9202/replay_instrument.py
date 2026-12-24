"""
Generate labelled windows from measured controls
================================================

Here the controls are simulated so the example can run on any machine.
Use a separate reference acquisition from your instrument in practice.
"""

import matplotlib.pyplot as plt
import numpy as np
from TypedUnit import ureg
import DeepPeak as dp

samples = np.arange(2400)
reference_mv = 6 + 100 * np.exp(-0.5 * ((samples % 100 - 50) / 5)**2)
controls = dp.Trace(signal=(reference_mv + np.random.default_rng(14).normal(0, 3.5, len(samples))) * ureg.mV, sampling_rate=2 * ureg.MHz)
instrument = dp.Instrument.from_trace(trace=controls, bit_depth=12, voltage_range=(-0.1 * ureg.V, 0.5 * ureg.V))
instrument.plot()
plt.show()

# %%
# Hold out entire synthetic acquisitions before training
# -------------------------------------------------------
# These splits share the same instrument calibration. Independent experimental
# runs are needed to measure transfer to other instruments or settings.
dataset = instrument.simulate(n_signals=100, overlap_probability=0.8, seed=42)
training, validation, test = dataset.split(seed=5)
print(len(training), len(validation), len(test))
model = dp.Model.pretrained(name="precision", instrument=instrument)
result = model.deconvolve(test[0])
result.plot(show_uncertainty=True)
plt.show()

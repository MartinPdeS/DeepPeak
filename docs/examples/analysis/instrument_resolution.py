"""
Measure sensitivity to instrument drift
========================================

V3 and V4 process identical doublets drawn from an empirical response.
The error bands show 95% Wilson intervals. This quick example uses few
trials. Increase the trial count before making a design decision.
"""

import matplotlib.pyplot as plt
import numpy as np
from TypedUnit import ureg
import DeepPeak as dp

samples = np.arange(2400)
reference = 6 + 100 * np.exp(-0.5 * ((samples % 100 - 50) / 5)**2)
noise = np.random.default_rng(14).normal(0, 3.5, len(samples))
controls = dp.Trace(signal=(reference + noise) * ureg.mV, sampling_rate=2 * ureg.MHz)
instrument = dp.Instrument.from_trace(trace=controls)
report = dp.Benchmark(instrument=instrument, models=["precision", "v3-precision", "wiener"], trials=16, seed=1465).run()
report.plot_resolution()
report.plot_dynamic_range()
report.plot_width_robustness()
report.plot_information()
plt.show()

"""
Choose precision on an independent calibration stream
======================================================

Select a coefficient precision using a five-count RMS budget on a
calibration record. Check integer arithmetic on a separate doublet.
The floating calculation keeps the stored coefficients unchanged.
"""

import matplotlib.pyplot as plt
import numpy as np
import DeepPeak as dp
from TypedUnit import ureg

samples = np.arange(160)
calibration = np.exp(-0.5 * ((samples[:, None] - [35, 83, 91]) / 5)**2) @ [3000, 4000, 2200]
model = dp.models.WaveformTiny(sigma=5)
pipeline = model.select_precision(adc=np.rint(calibration).astype(int), max_rmse=5, clock_frequency=125 * ureg.MHz)
print(pipeline.report())

adc = np.rint(np.exp(-0.5 * ((samples[:, None] - [61, 71]) / 5)**2) @ [3600, 2600]).astype(int)
result = pipeline.compare_arithmetic(adc=adc)
figure, axes = plt.subplots(2, 1, sharex=True, constrained_layout=True)
axes[0].plot(samples, adc, label="Input")
axes[0].plot(samples, result["integer"], label="Integer CNN")
axes[0].legend()
axes[0].set_ylabel("ADC counts")
axes[1].plot(samples, result["floating"] - result["integer"])
axes[1].set(xlabel="Sample after alignment", ylabel="Difference (counts)")
plt.show()

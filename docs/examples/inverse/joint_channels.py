"""
Resolve a doublet across synchronized detectors
================================================

Two detectors see the same particles with different brightness. Both time
coordinates and all four heights are unknown. Each channel has independent
noise with RMS 0.035 relative to its reference height.
"""

import numpy as np
import matplotlib.pyplot as plt
import DeepPeak as dp
from TypedUnit import ureg

samples = np.arange(128)
times = [61, 67]
heights = np.array([[1, 0.7], [0.3, 1.0]])
clean = heights @ np.exp(-0.5 * ((samples - np.asarray(times)[:, None]) / 5) ** 2)
observed = clean + np.random.default_rng(42).normal(0, 0.035, clean.shape)
reference = 100 * ureg.mV
traces = tuple(dp.Trace(signal=row * reference, sampling_rate=2 * ureg.MHz) for row in observed)
model = dp.models.Joint(amplitude=reference, noise_std=3.5 * ureg.mV, sigma=2.5 * ureg.us)
result = model.deconvolve(traces)
print(result.arrival_times.to("us"))
print(result.event_table(time_unit=ureg.us, signal_unit=ureg.mV))
print(result.diagnostics)
result.plot(channel=0, time_unit=ureg.us, signal_unit=ureg.mV)
plt.show()

# %%
# Count and height uncertainty
# ------------------------------------------------------------
# The fitted waveform is rendered from events. The direct Scientific CNN
# waveform has a separate inspection view.
result.plot_uncertainty()
plt.show()

# %%
# Timing and height correlations
# -------------------------------------------------------
# These are local references at the fitted solution. Event selection
# errors and systematic model mismatch are outside the calculation.
result.plot_precision()
plt.show()

# %%
# Export a shareable HTML file
# ----------------------------
# The report embeds the plots so no web service is needed.
#
# .. code-block:: python
#
#    result.report(path="doublet.html", time_unit=ureg.us, signal_unit=ureg.mV)

# %%
# Repeated fits and the Fisher ellipse
# ------------------------------------------
# Count changes remain in the table. The cloud uses fits with two events.
draws = result.bootstrap(trials=128, seed=625)
print(draws["count"].value_counts())
result.plot_tradeoff(draws=draws, signal_unit=ureg.mV)
plt.show()

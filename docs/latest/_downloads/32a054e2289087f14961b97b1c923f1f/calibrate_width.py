"""
Calibrate width with isolated pulses
====================================

Estimate the common Gaussian width from 25 independent reference traces.
The pulse positions and heights vary between acquisitions.
"""

import matplotlib.pyplot as plt
import numpy as np
import DeepPeak as dp
from TypedUnit import ureg

rng = np.random.default_rng(92106)
samples = np.arange(128)
centers = rng.uniform(40, 88, (25, 1))
heights_mv = rng.uniform(90, 210, (25, 1))
controls_mv = heights_mv * np.exp(-0.5 * ((samples - centers) / 6) ** 2)
controls_mv += rng.normal(0, 5.25, controls_mv.shape)
kernel = dp.kernels.Gaussian.from_isolated(
    signals=controls_mv * ureg.mV, amplitude=150 * ureg.mV
)
print(f"Estimated sigma {kernel.sigma:.2f} samples, simulated sigma 6 samples")

# %%
# Compare the calibrated shape with the references
# ------------------------------------------------
# The known centers and heights are used only to align this plot.
# The calibration above receives the original voltage traces.
figure, axis = plt.subplots(figsize=(7, 3.5), layout="constrained")
axis.plot(
    (samples - centers).T, (controls_mv / heights_mv).T, color="#563aae", alpha=0.16
)
offsets = np.linspace(-24, 24, 300)
axis.plot(
    offsets,
    np.exp(-0.5 * (offsets / kernel.sigma) ** 2),
    color="#c11e54",
    linewidth=2,
    label="Calibrated shape",
)
axis.set(
    xlim=(-24, 24),
    xlabel="Offset from true center (samples)",
    ylabel="Fraction of true height",
)
axis.legend()
plt.show()

# %%
# Use the resulting kernel on separate measurements taken at the same
# sampling rate. Recalibrate when the acquisition filter changes.

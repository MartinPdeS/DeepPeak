"""
Estimate the local resolution limit of a doublet
==================================================

Assume two Gaussian pulses of heights 100 and 70 mV, known common sigma
of five samples and independent Gaussian noise of RMS 3.5 mV. Evaluate
the local lower bounds on estimator standard deviation. These assume
known count and local unbiasedness. They do not predict CNN success.
"""

import matplotlib.pyplot as plt
import numpy as np
import DeepPeak as dp

gaps = np.linspace(3, 16, 105)
figure, axes = plt.subplots(1, 2, figsize=(10, 4), constrained_layout=True)
for fit_width, label in [(False, "Calibrated width"), (True, "Unknown shared width")]:
    bounds = []
    for gap in gaps:
        result = dp.metrics.gaussian_bounds(
            samples=np.arange(128),
            centers=[64 - gap / 2, 64 + gap / 2],
            heights=[100, 70],
            sigma=5,
            noise_std=3.5,
            fit_width=fit_width,
        )
        bounds.append(result["std"][:4])
    values = np.array(bounds)
    axes[0].semilogy(gaps, values[:, 1], label=label)
    axes[1].semilogy(gaps, 100 * values[:, 3] / 70, label=label)
axes[0].set_ylabel("Weak pulse timing bound (samples)")
axes[1].set_ylabel("Weak pulse height bound (%)")
for axis in axes:
    axis.set_xlabel("Separation (samples)")
    axis.legend(frameon=False)
    axis.grid(alpha=0.2)
plt.show()

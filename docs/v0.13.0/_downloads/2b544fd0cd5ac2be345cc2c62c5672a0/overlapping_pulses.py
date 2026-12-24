"""
Recover amplitudes of overlapping pulses
========================================

How much does a neighbour change the value measured at a pulse center?
Use two Gaussian pulses with known centers and widths to check a closed-form
amplitude estimate against the simulated ground truth.
"""

# %%
# Generate the reference signal
# -----------------------------
# Each pulse has a standard deviation of six samples. The centers are only
# eight samples apart, so the two contributions overlap substantially.
import matplotlib.pyplot as plt
import numpy as np
from DeepPeak.detection import ClosedFormSolver

samples = np.arange(90)
centers = np.array([40, 48])
sigma_samples = 6.0
amplitudes = np.array([1.0, 0.6])
components = amplitudes[:, None] * np.exp(-0.5 * ((samples - centers[:, None]) / sigma_samples) ** 2)
signal = components.sum(axis=0)

# %%
# Recover the two component amplitudes
# ------------------------------------
# Supply the signal at the known centers to the solver. Each measurement
# includes a calculable contribution from the other Gaussian.
observed = signal[centers]
recovered = ClosedFormSolver(sigma=sigma_samples).run(centers=centers, center_samples=observed)
print("Observed center values (V):", observed.round(3))
print("Recovered amplitudes (V):", recovered.round(3))

# %%
# Compare with the known components
# ---------------------------------
# The smaller pulse contributes 0.6 V at its center, where the summed signal
# reads about 1.01 V. The recovery uses the prescribed centers, common width,
# zero baseline and noise-free signal. Errors in these inputs affect the estimate.
fig, ax = plt.subplots(figsize=(8, 3.5), layout="constrained")
ax.plot(samples, signal, color="0.2", label="Observed sum")
for i, component in enumerate(components):
    ax.plot(samples, component, linestyle="--", label=f"Component {i + 1}")
ax.scatter(centers, observed, color="0.2", label="Observed at centers", zorder=3)
ax.scatter(centers, recovered, marker="x", color="C3", label="Recovered amplitudes", zorder=3)
ax.set(xlabel="Sample index", ylabel="Signal (V)", xlim=(20, 68))
ax.legend()
plt.show()

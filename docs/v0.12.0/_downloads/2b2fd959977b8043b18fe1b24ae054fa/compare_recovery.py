"""
Check the FPGA readout under width errors
=========================================

Use the frozen integer simulation scores. Each point requires exactly
two events, each within two samples and 10% of its true height. The
reference pulses have σ of five samples and 3.5% RMS input noise.
"""

import matplotlib.pyplot as plt
import DeepPeak as dp

scores = dp.models.leaderboard()
nominal = scores[(scores.width == 5) & (scores.noise == 0.035) & ~scores.weak & (scores.gap > 0)]
figure, axes = plt.subplots(1, 2, layout="constrained", figsize=(10, 4.5), sharey=True)
figure.suptitle("FPGA event recovery   /   512 synthetic pairs per point", weight="bold")
for name, color in zip(("v2", "v3-nano", "v3-standard", "v3-precision"), ("#405069", "#bb571d", "#007f79", "#6237ae")):
    rows = nominal[nominal.model == name]
    pairs = rows[rows.configured == 5].sort_values("gap")
    drift = rows[rows.gap == 8].sort_values("configured")
    for axis, x, data in zip(axes, (pairs.gap, 20 * (drift.configured - 5)), (pairs, drift)):
        probability = data.hardware_joint
        error = (probability * (1 - probability) / data.trials) ** 0.5
        axis.errorbar(x, 100 * probability, yerr=100 * error, marker="o", capsize=3, label=name, color=color)
axes[0].set(xlabel="Separation (samples)", ylabel="Both pulses recovered (%)", xticks=[4, 6, 8, 10], ylim=(0, 105))
axes[1].set(xlabel="Configured width error (%) at 8 samples", xticks=[-10, 0, 10])
axes[0].legend(frameon=False)
for axis in axes:
    axis.grid(alpha=0.15)
    axis.spines[["top", "right"]].set_visible(False)
plt.show()

# %%
# Error bars show one binomial standard error across independent windows.
# Models share the same simulated windows. Compare their scores as paired
# observations when estimating uncertainty on a difference.

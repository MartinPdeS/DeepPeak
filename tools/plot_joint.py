"""Render paired recovery with pointwise Wilson intervals and count errors."""

from pathlib import Path
import argparse
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import binomtest

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--input", type=Path, default=Path("joint-study"))
args = parser.parse_args()
table = pd.read_csv(args.input / "recovery.csv")
balanced = pd.read_csv(args.input / "validation.csv")
figure, axes = plt.subplots(1, 2, figsize=(11, 4.7), layout="constrained", sharey=True)
figure.suptitle("Recovery of both pulses in the first detector", fontsize=17, fontweight="bold", color="#13334c")
for axis, ratio in zip(axes, (0.7, 0.25)):
    for name, color, marker, label in [("Scientific", "#6347ab", "s", "Scientific + refinement"), ("Joint", "#bd501b", "^", "Joint, one detector"), ("Dual", "#00796b", "o", "Joint, two detectors")]:
        group = table.query("model==@name and width==5 and noise==0.035 and ratio==@ratio and gap>0").sort_values("gap")
        intervals = np.array([binomtest(int(row.hits), int(row.trials)).proportion_ci(method="wilson") for row in group.itertuples()])
        axis.plot(group.gap, 100 * group.recovery, color=color, marker=marker, label=label, lw=2)
        axis.fill_between(group.gap.to_numpy(), 100 * intervals[:, 0], 100 * intervals[:, 1], color=color, alpha=0.1)
    axis.set(title=f"Height ratio  1 : {ratio:g}", xticks=[4, 6, 8, 10], ylim=(0, 105), xlabel="Pulse separation (samples)")
    axis.spines[["right", "top"]].set_visible(False)
    axis.grid(axis="y", alpha=0.25)
axes[0].set_ylabel("All-trace success (%)")
axes[1].legend(frameon=False, loc="upper left", fontsize=9)
figure.supxlabel(f"{table.trials.iloc[0]} simulations per point   •   95% Wilson intervals   •   σ = 5 samples   •   noise SD = 0.035", fontsize=10, color="#475966")
figure.savefig(args.input / "recovery.png", dpi=150)
figure.savefig(args.input / "recovery.svg")
figure, axis = plt.subplots(figsize=(6, 5), layout="constrained")
counts = pd.crosstab(balanced["count"], balanced.selected).reindex(index=range(5), columns=range(5), fill_value=0)
fraction = counts.div(counts.sum(1), axis=0).to_numpy()
axis.imshow(fraction, cmap="Blues", vmin=0, vmax=1)
for (i, j), value in np.ndenumerate(fraction):
    axis.text(j, i, f"{100 * value:.1f}%", ha="center", va="center", color="white" if value > 0.55 else "#13334c")
axis.set(title=f"Count selection   /   {len(balanced):,} simulated clusters", xlabel="Selected count", ylabel="True count", xticks=range(5), yticks=range(5))
figure.savefig(args.input / "counts.svg")

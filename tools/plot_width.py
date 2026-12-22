"""Reproduce the width sensitivity comparison from the paired simulation table."""

from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1] / "docs/source/benchmarks"
    data = pd.read_csv(root / "width.csv")
    ink, muted, grid = "#191b39", "#515f76", "#dce2ed"
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 11,
            "text.color": ink,
            "axes.labelcolor": ink,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.spines.left": False,
            "axes.edgecolor": grid,
            "xtick.color": muted,
            "ytick.color": muted,
            "xtick.major.size": 0,
            "ytick.major.size": 0,
            "svg.hashsalt": "width",
        }
    )
    figure, panels = plt.subplots(1, 2, figsize=(12, 5.9))
    figure.subplots_adjust(left=0.075, right=0.975, bottom=0.235, top=0.685, wspace=0.24)
    figure.text(0.068, 0.905, "What happens when the pulse width is wrong?", fontsize=21, weight="bold")
    figure.text(0.068, 0.839, "The fixed and adaptive fits start at σ = 5 samples. Calibration estimates σ from 25 separate pulses at each width.", fontsize=11.5, color=muted)
    colors = ["#bc402d", "#6c3bca", "#00786e"]
    for panel, scenario, field, title in zip(panels, ["single", "doublet"], ["overcount", "exact"], ["False splits     /     lower is better", "Doublets recovered     /     higher is better"]):
        summary = data[data.scenario == scenario].groupby(["method", "true_sigma"])[[field, "traces"]].sum()
        for index, (method, label, marker) in enumerate([("fixed", "Fixed width", "o"), ("adaptive", "Adaptive fit", "^"), ("calibrated", "Calibrated width", "s")]):
            values = summary.loc[method]
            fraction = values[field].to_numpy() / values.traces.to_numpy()
            n = values.traces.to_numpy()
            half = 1.96 * np.sqrt(fraction * (1 - fraction) / n + 1.96**2 / (4 * n * n)) / (1 + 1.96**2 / n)
            mid = (fraction + 1.96**2 / (2 * n)) / (1 + 1.96**2 / n)
            position = values.index.to_numpy() + (index - 1) * 0.105
            panel.errorbar(position, 100 * fraction, yerr=100 * np.maximum(0, [fraction - mid + half, mid + half - fraction]), marker=marker, ms=6.5, color=colors[index], capsize=3, linestyle=["-", "--", "-"][index], linewidth=2, elinewidth=1, label=label)
        panel.set(ylim=(-6, 107), xlim=(2.65, 7.35), xticks=np.arange(3, 8), xlabel="True Gaussian σ (samples)", yticks=np.arange(0, 101, 25), yticklabels=["0%", "25%", "50%", "75%", "100%"])
        panel.grid(axis="y", color=grid)
        panel.set_title(title, loc="left", pad=12, color=ink, weight="bold", fontsize=13)
    figure.legend(*panels[0].get_legend_handles_labels(), loc="center left", bbox_to_anchor=(0.054, 0.777), frameon=False, ncol=3)
    figure.text(0.068, 0.096, "Per width, 100 simulated singles and 300 doublets at gaps of 6, 8 and 10 samples. A recovered pair has exactly two centers,", color=muted, fontsize=10)
    figure.text(0.068, 0.054, "both within 2 samples of truth. Bars show approximate 95% Wilson intervals conditional on the calibration. Flagged fits are included.", color=muted, fontsize=10)
    path = root / "width.svg"
    figure.savefig(path, metadata={"Date": None})
    path.write_text("\n".join(line.rstrip() for line in path.read_text().splitlines()) + "\n")

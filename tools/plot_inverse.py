"""Reproduce the neural doublet figure from the packaged detector and benchmark table."""

from pathlib import Path
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
from DeepPeak.detectors import NeuralDeconvolution

if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1] / "docs/source/benchmarks"
    data = pd.read_csv(root / "inverse.csv")
    data = data.loc[(data.scenario == "doublet") & (data.gap <= 12)]
    ink, violet, coral, teal, muted, grid = "#161837", "#6d39c5", "#cb4329", "#007776", "#505b74", "#dee3ef"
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
            "svg.hashsalt": "deeppeak-inverse",
        }
    )
    figure = plt.figure(figsize=(12, 9.3), facecolor="white")
    figure.text(0.07, 0.944, "Can a neural network separate a doublet?", size=23, weight="bold")
    figure.text(0.07, 0.902, "The unrolled network proposes the centers. A joint Gaussian fit refines their positions and heights.", size=12, color=muted)
    legends = [Line2D([], [], marker="o", ms=5, color="#8492aa", ls=""), Line2D([], [], lw=2, color=ink), Line2D([], [], ls="--", color=muted), Line2D([], [], lw=3, color=violet), Line2D([], [], lw=3, color=coral)]
    figure.legend(legends, ["Samples", "Fitted sum", "True pulses", "Fit 1", "Fit 2"], ncol=5, frameon=False, loc="center left", bbox_to_anchor=(0.06, 0.857))
    layout = figure.add_gridspec(1, 2, left=0.08, right=0.975, bottom=0.545, top=0.75, wspace=0.16)
    axis_samples = np.arange(128) - 64
    detector = NeuralDeconvolution()
    for col, gap in enumerate((8, 4)):
        axis = figure.add_subplot(layout[col])
        centers = np.array([-gap / 2, gap / 2])
        heights = np.array([1.0, 0.7])
        clean = (heights[:, None] * np.exp(-0.5 * ((axis_samples - centers[:, None]) / 5) ** 2)).sum(axis=0)
        observed = clean + np.random.default_rng(42).normal(0, 0.035, 128)
        events = detector.detect(observed)
        smooth = np.linspace(-22, 22, 601)
        for center, height, color in zip(events.positions - 64, events.heights, (violet, coral), strict=True):
            component = height * np.exp(-0.5 * ((smooth - center) / 5) ** 2)
            axis.fill_between(smooth, component, color=color, alpha=0.14)
            axis.plot(smooth, component, color=color, lw=2.6)
        for center, height in zip(centers, heights):
            axis.plot(smooth, height * np.exp(-0.5 * ((smooth - center) / 5) ** 2), ls="--", color=muted, lw=1.5)
        axis.scatter(axis_samples, observed, s=22, color="#8492aa", edgecolor="white", lw=0.6, zorder=4)
        axis.plot(axis_samples, events.reconstruct(), color=ink, lw=2)
        axis.set(xlim=(-22, 22), ylim=(-0.14, 1.77), xlabel="Sample relative to midpoint", xticks=[-20, -10, 0, 10, 20], yticks=[0, 0.5, 1, 1.5])
        if col == 0:
            axis.set_ylabel("Amplitude (a.u.)")
        axis.grid(axis="y", color=grid)
        axis.set_axisbelow(True)
        status = "Ambiguous" if events.ambiguous.any() else "Resolved"
        axis.set_title(f"{gap} samples apart   /   {status}", loc="left", pad=28, size=15, weight="bold", color=ink)
        axis.text(0, 1.04, f"Fitted heights   {events.heights[0]:.2f} and {events.heights[1]:.2f}", transform=axis.transAxes, color=muted)
    figure.text(0.07, 0.439, "Both centers recovered within two samples", weight="bold", size=16)
    axis = figure.add_axes([0.09, 0.171, 0.87, 0.20])
    for name, key, color, style, marker, label in [
        ("unrolled_raw", "exact", violet, "-", "o", "Neural only"),
        ("unrolled", "unflagged_exact", teal, "--", "s", "Neural + fit, unflagged"),
        ("sparse", "exact", coral, "-.", "^", "Sparse + fit"),
        ("compact_fusion", "exact", muted, ":", "D", "Compact fusion"),
    ]:
        group = data[data.method == name]
        axis.plot(group.gap, 100 * group[key] / group.traces, lw=2.4, color=color, marker=marker, ms=6, markerfacecolor="white", linestyle=style, label=label)
    axis.set(xlim=(1.8, 12.2), ylim=(-6, 106), xticks=np.arange(2, 13), yticks=np.arange(0, 101, 25), yticklabels=["0%", "25%", "50%", "75%", "100%"], xlabel="True separation (samples)")
    axis.grid(axis="y", color=grid)
    axis.legend(loc="lower left", bbox_to_anchor=(-0.032, 1.02), ncol=4, frameon=False, columnspacing=1.1, fontsize=10.4)
    figure.text(0.07, 0.083, "100 independent simulations per spacing. True heights 1.00 and 0.70 a.u. Gaussian width σ = 5 samples, noise SD = 0.035 a.u.", color=muted, fontsize=10)
    figure.text(0.07, 0.053, "The unflagged curve counts only correct fits that pass the ambiguity checks, including comparison with one wider pulse.", color=muted, fontsize=10)
    figure_path = root / "inverse.svg"
    figure.savefig(figure_path, metadata={"Date": None})
    figure_path.write_text("\n".join(line.rstrip() for line in figure_path.read_text().splitlines()) + "\n")

"""Paired, seeded waveform resolution experiments."""

from dataclasses import replace
from itertools import product
import numpy as np
import pandas as pd
from .benchmarking import _match_peaks
from .core.types import Trace
from .waveforms import _core


class ResolutionReport:
    """Summary table per model and condition with paired-trial diagnostic plots."""

    def __init__(self, *, rows):
        self.table = pd.DataFrame(rows)

    def _plot(self, *, x, y, label):
        """Draw one series per model, equally averaging all other conditions."""
        import matplotlib.pyplot as plt

        figure, axis = plt.subplots(constrained_layout=True)
        for name, rows in self.table.dropna(subset=[x]).groupby("model"):
            series = rows.groupby(x)[y].mean()
            axis.plot(series.index, series, "o-", label=name)
        axis.set(xlabel=x.replace("_", " "), ylabel=label)
        axis.legend(frameon=False)
        return figure

    def plot_resolution(self):
        """Return the all-events success rate versus separation in samples."""
        return self._plot(x="gap_samples", y="joint", label="Timing and height success")

    def plot_amplitude_error(self):
        """Return mean absolute relative error on timing matches."""
        return self._plot(x="gap_samples", y="height_mae", label="Relative height MAE")

    def plot_timing_error(self):
        """Return timing errors on matched events in samples."""
        return self._plot(x="gap_samples", y="timing_mae", label="Timing MAE (samples)")

    def plot_robustness(self):
        """Return pair recovery versus true Gaussian width."""
        return self._plot(x="sigma_samples", y="joint", label="Timing and height success")

    def plot_pareto(self):
        """Return accuracy versus nonzero products for hardware-compatible models."""
        return self._plot(x="products", y="joint", label="Timing and height success")

    def to_csv(self, path):
        """Write all waveform metrics with physical or relative unit labels."""
        self.table.to_csv(path, index=False, float_format="%.6g")

    def heatmap(self, *, model):
        """Return recovery versus spacing and width for a named model."""
        import matplotlib.pyplot as plt

        matrix = self.table.query("model == @model").pivot_table(index="sigma_samples", columns="gap_samples", values="joint")
        if matrix.empty:
            raise ValueError("Unknown model.")
        figure, axis = plt.subplots(constrained_layout=True)
        image = axis.imshow(matrix, vmin=0, vmax=1, origin="lower", aspect="auto")
        axis.set_xticks(range(len(matrix.columns)), matrix.columns)
        axis.set_yticks(range(len(matrix)), matrix.index)
        axis.set(xlabel="Separation (samples)", ylabel="Input σ (samples)", title=model)
        figure.colorbar(image, label="Timing and height success")
        return figure


def sweep(*, benchmark):
    """Run continuous-center doublets at fixed unit reference height and additive noise."""
    if not benchmark.models or not isinstance(benchmark.trials, int) or benchmark.trials < 1:
        raise ValueError("Provide models and a positive trial count.")
    if not np.isfinite(benchmark.tolerance) or benchmark.tolerance < 0:
        raise ValueError("Provide nonnegative sample tolerance.")
    names = [model.name for model in benchmark.models]
    if "instrument" in names:
        raise ValueError("Provide the calibrated instrument for an empirical waveform benchmark.")
    if len(set(names)) != len(names):
        raise ValueError("Use distinct models.")
    rng = np.random.default_rng(benchmark.seed)
    samples = np.arange(128)
    rows = []
    for gap, snr, ratio, sigma in product(benchmark.separation, benchmark.snr, benchmark.amplitude_ratio, benchmark.pulse_width):
        if not np.all(np.isfinite([gap, snr, ratio, sigma])) or not (0 < gap <= 48 and 0 < ratio <= 1 and 4 <= sigma <= 6):
            raise ValueError("Expected finite SNR in dB, gap in (0,48], ratio in (0,1] and sigma in [4,6].")
        metrics = {name: [] for name in names}
        models = [replace(model, sigma=sigma if benchmark.calibrated else model.sigma, baseline=0, amplitude=1, sampling_rate=None) for model in benchmark.models]
        for _ in range(benchmark.trials):
            centers = rng.uniform(58, 70) + np.array([-gap / 2, gap / 2])
            heights = rng.uniform(0.65, 1.3) * rng.permutation([1.0, ratio])
            offset = samples[:, None] - centers
            measured = np.exp(-0.5 * (offset / sigma) ** 2) @ heights
            trace = Trace(signal=measured + rng.normal(0, 10 ** (-snr / 20), len(samples)))
            for model in models:
                result = model.deconvolve(trace)
                target = np.exp(-0.5 * (offset / (result.target_ratio * sigma)) ** 2) @ heights
                events = result.detect(interpolate=benchmark.interpolate)
                a, b = _match_peaks(centers, events.positions, benchmark.tolerance)
                timings = abs(events.positions[b] - centers[a])
                errors = abs(events.heights[b] / heights[a] - 1)
                exact = len(a) == 2 == len(events)
                absolute = abs(result.output - target)
                coverage = np.nan if model.name == "sparse" else np.mean((absolute <= result.uncertainty)[target > 0.1])
                metrics[model.name].append([exact, exact and np.all(errors <= 0.1), len(events) - len(b), 2 - len(a), timings.sum(), errors.sum(), np.sum(absolute**2), np.sum(target**2), np.mean(result.residual**2), coverage])
        for name, trials in metrics.items():
            timing, joint, extra, missed, time, height, error, power, residual, coverage = np.mean(trials, 0)
            matches = 2 - missed
            core = None if name in ("sparse", "scientific", "scientific-gaussian") else _core(model=name, width=next(m.sigma for m in models if m.name == name))
            rows.append(
                dict(
                    model=name,
                    gap_samples=gap,
                    snr_db=snr,
                    ratio=ratio,
                    sigma_samples=sigma,
                    trials=len(trials),
                    target_ratio=next(model.target_ratio for model in models if model.name == name),
                    timing=timing,
                    joint=joint,
                    extra=extra,
                    missed=missed,
                    timing_mae=time / matches if matches else np.nan,
                    height_mae=height / matches if matches else np.nan,
                    nrmse=np.sqrt(error / power),
                    forward_rms=np.sqrt(residual),
                    coverage=coverage,
                    products=core.resources["nonzero_products"] if core else np.nan,
                    clocks=core.latency if core else np.nan,
                )
            )
    if not rows:
        raise ValueError("Each benchmark axis needs a value.")
    return ResolutionReport(rows=rows)

"""Controlled paired studies on instrument-derived synthetic windows."""

from dataclasses import dataclass
import numpy as np
import pandas as pd
from .benchmarking import _match_peaks
from .detection.width import fit_gaussians
from .detectors import Sparse
from .kernels import Gaussian
from .metrics import gaussian_bounds
from .waveforms import Model, _read_peaks


@dataclass(frozen=True, kw_only=True)
class InstrumentReport:
    """One row per model and condition with acquisition-level statistics."""

    results: pd.DataFrame

    def _curve(self, *, x, y, label, axis_name):
        """Show one-factor changes with the nominal condition as a common point."""
        import matplotlib.pyplot as plt

        figure, axis = plt.subplots(layout="constrained")
        data = self.results[self.results.axis.isin(("nominal", x))]
        for name, rows in data.groupby("model"):
            rows = rows.sort_values(x)
            axis.plot(rows[x], rows[y], "o-", label=name)
            if y == "joint":
                axis.fill_between(rows[x].to_numpy(), rows.lower.to_numpy(), rows.upper.to_numpy(), alpha=0.12)
        axis.set(xlabel=axis_name, ylabel=label)
        axis.legend(frameon=False)
        return figure

    def plot_resolution(self):
        """Plot joint success with 95% Wilson intervals."""
        return self._curve(x="gap", y="joint", label="Joint success", axis_name="Separation (samples)")

    def plot_dynamic_range(self):
        """Plot joint recovery against weak-to-strong ratio."""
        return self._curve(x="ratio", y="joint", label="Joint success", axis_name="Second / first height")

    def plot_noise_robustness(self):
        """Plot sensitivity to additive noise."""
        return self._curve(x="noise", y="joint", label="Joint success", axis_name="Noise RMS multiplier")

    def plot_width_robustness(self):
        """Plot sensitivity to true pulse-width drift."""
        return self._curve(x="width", y="joint", label="Joint success", axis_name="True width multiplier")

    def plot_amplitude_bias(self):
        """Plot signed relative height error among matched events."""
        return self._curve(x="gap", y="bias", label="Mean relative bias", axis_name="Separation (samples)")

    def plot_uncertainty_calibration(self):
        """Plot absolute error band coverage on active samples."""
        figure = self._curve(x="gap", y="coverage", label="Coverage", axis_name="Separation (samples)")
        figure.axes[0].axhline(0.9, ls="--", color="gray")
        return figure

    def plot_hardware_efficiency(self):
        """Plot nominal joint success against nonzero products."""
        return self._curve(x="products", y="joint", label="Joint success", axis_name="Nonzero products")

    def plot_information(self):
        """Show the local Gaussian timing bound alongside empirical timing RMSE."""
        figure = self._curve(x="gap", y="timing_rmse", label="Timing (samples)", axis_name="Separation (samples)")
        curve = self.results[self.results.axis.isin(("nominal", "gap"))].groupby("gap").bound.first()
        figure.axes[0].plot(curve.index, curve, "k--", label="Gaussian reference bound")
        figure.axes[0].legend(frameon=False)
        return figure


def compare_instrument(*, benchmark):
    """Compare models with paired random draws while varying one factor at a time."""
    instrument = benchmark.instrument
    calibration = instrument.calibration
    if calibration is None or type(benchmark.trials) is not int or benchmark.trials < 1 or not benchmark.models or not np.isfinite(benchmark.tolerance) or benchmark.tolerance < 0:
        raise ValueError("Supply calibration, models, a nonnegative tolerance and a positive trial count.")
    scale = np.percentile(calibration.heights, 90)
    sigma = calibration.sigma
    baseline = np.median(calibration.background)
    grid = np.arange(128)
    models = {}
    for choice in benchmark.models:
        if isinstance(choice, str):
            if choice in ("sparse", "wiener", "fit"):
                name, model = choice, None
            else:
                model = Model.pretrained(name=choice, instrument=instrument)
                name = model.name
        else:
            name, model = choice.name, choice
        if name in models:
            raise ValueError("Use distinct models.")
        models[name] = model
    nominal = dict(gap=1.6 * sigma, ratio=1.0, noise=1.0, width=1.0)
    conditions = [("nominal", nominal)]
    for axis, values in dict(gap=benchmark.separation, ratio=(0.01, 0.1, 0.25, 0.5, 0.75), noise=(0.5, 1.5, 2.0), width=(0.8, 0.9, 1.1, 1.2)).items():
        conditions.extend((axis, {**nominal, axis: value}) for value in dict.fromkeys(values) if not np.isclose(value, nominal[axis]))
    rows = []
    for axis, settings in conditions:
        gap, ratio, noise, width = (settings[key] for key in ("gap", "ratio", "noise", "width"))
        samples = instrument.simulate(n_signals=benchmark.trials, seed=benchmark.seed, event_count=2, separation=gap, ratio=ratio, width_factor=width, noise_factor=noise)
        rms = calibration.noise_rms * noise
        bound = np.nan
        if rms > 0:
            try:
                bound = gaussian_bounds(samples=grid, centers=63.5 + np.array([-gap / 2, gap / 2]), heights=[scale, scale * ratio], sigma=sigma * width, noise_std=rms, fit_baseline=True)["std"][0]
            except ValueError:
                bound = np.inf
        for name, model in models.items():
            core = model.to_fpga() if hasattr(model, "to_fpga") else None
            success = extra = matches = covered = active = 0
            squared = bias = wave_error = 0.0
            for i, truth in enumerate(samples.events):
                trace = samples[i]
                target_ratio = model.target_ratio if model is not None else 0.26
                target = np.exp(-0.5 * ((grid[:, None] - truth.positions) / (target_ratio * truth.widths)) ** 2) @ truth.heights
                if model is not None:
                    result = model.deconvolve(trace)
                    events = result.events
                    positions = events.positions
                    heights = events.heights
                    output = result.output
                    band = result.uncertainty
                    mask = target > 0.05 * scale
                    covered += np.count_nonzero(mask & (abs(output - target) <= getattr(band, "magnitude", band)))
                    active += mask.sum()
                elif name == "wiener":
                    padded = np.pad(trace.signal - baseline, 64)
                    offset = np.arange(-128, 128)
                    response = np.fft.rfft(np.fft.ifftshift(np.exp(-0.5 * (offset / sigma) ** 2)))
                    desired = np.fft.rfft(np.fft.ifftshift(np.exp(-0.5 * (offset / (0.26 * sigma)) ** 2)))
                    output = np.fft.irfft(np.fft.rfft(padded) * desired * response.conj() / (abs(response) ** 2 + max(1e-8, 128 * (rms / scale) ** 2)))[64:-64]
                    _, positions, heights = _read_peaks(values=output, height=0.2 * scale, prominence=0.5 * rms, interpolate=True)
                else:
                    if name == "fit":
                        estimates = [fit_gaussians(samples=grid, observed=(trace.signal - baseline) / scale, centers=np.clip(trace.signal.argmax() + np.array([-1, 1]) * sigma * start, 0, 127), sigma=sigma, bounds=(0.6 * sigma, 1.4 * sigma)) for start in (0.5, 1.5)]
                        best = min(estimates, key=lambda estimate: estimate.cost)
                        positions = best.x[:2] if best.success else np.empty(0)
                        heights = best.x[2:4] * scale if best.success else np.empty(0)
                    else:
                        events = trace.detect(Sparse(kernel=Gaussian(sigma=sigma)))
                        positions, heights = events.positions, events.heights
                    output = np.exp(-0.5 * ((grid[:, None] - positions) / (0.26 * sigma)) ** 2) @ heights
                expected, found = _match_peaks(truth.positions, positions, benchmark.tolerance)
                relative = heights[found] / truth.heights[expected] - 1
                success += int(len(found) == len(positions) == 2 and np.all(abs(relative) <= 0.1))
                extra += len(positions) - len(found)
                matches += len(found)
                squared += np.sum((positions[found] - truth.positions[expected]) ** 2)
                bias += relative.sum()
                wave_error += np.mean(((output - target) / scale) ** 2)
            n = benchmark.trials
            probability = success / n
            center = (success + 1.96**2 / 2) / (n + 1.96**2)
            radius = 1.96 * np.sqrt(n * probability * (1 - probability) + 1.96**2 / 4) / (n + 1.96**2)
            rows.append(
                dict(
                    model=name,
                    axis=axis,
                    **settings,
                    trials=n,
                    seed=benchmark.seed,
                    joint=probability,
                    lower=center - radius,
                    upper=center + radius,
                    extra=extra / n,
                    missed=2 - matches / n,
                    timing_rmse=np.sqrt(squared / matches) if matches else np.nan,
                    bias=bias / matches if matches else np.nan,
                    rmse=np.sqrt(wave_error / n),
                    coverage=covered / active if active else np.nan,
                    bound=bound,
                    products=core.resources["nonzero_products"] if core else np.nan,
                    latency=core.latency if core else np.nan,
                )
            )
    return InstrumentReport(results=pd.DataFrame(rows))

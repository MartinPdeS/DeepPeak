"""Paired synthetic waveform evaluation and hardware-constrained selection."""

from dataclasses import dataclass, replace
from pathlib import Path
import numpy as np
import pandas as pd
from .benchmarking import _match_peaks
from .fpga import Constraints, DisconnectedLayer
from .waveforms import Calibration, WaveformV3, WaveformV4, _read_peaks, _noise_rms


def leaderboard():
    """Return a fresh DataFrame of frozen synthetic scores by model and condition."""
    return pd.read_csv(Path(__file__).parent / "weights" / "leaderboard.csv")


def _trials(*, width, noise, gap, trials, seed, weak, target_ratio):
    """Generate identical independent records for neural and hardware comparisons."""
    rng = np.random.default_rng([seed, round(gap * 1000) + 1000])
    centers = rng.uniform(55, 73, (trials, 1)) + np.array([-gap / 2, gap / 2])
    heights = rng.uniform(0.45, 1.3, centers.shape)
    if gap <= 0:
        heights[:, 1] = 0
    if gap < 0:
        heights[:] = 0
    if weak:
        heights[:, 1] = heights[:, 0] / 4
    distance = np.arange(128)[None, :, None] - centers[:, None, :]
    signal = (np.exp(-0.5 * (distance / width) ** 2) * heights[:, None]).sum(2)
    signal += rng.normal(0, noise, signal.shape)
    target = (np.exp(-0.5 * (distance / (width * target_ratio)) ** 2) * heights[:, None]).sum(2)
    return centers, heights, signal, target


def evaluate(*, core, width, noise, gap, trials, seed, weak=False):
    """Score guarded independent windows in reference units with exact event counts."""
    centers, heights, signal, target = _trials(width=width, noise=noise, gap=gap, trials=trials, seed=seed, weak=weak, target_ratio=core.target_ratio)
    guard = max(24, core.resources["lookahead"])
    padded = np.pad(signal, ((0, 0), (guard, guard)))
    codes = np.floor(padded.ravel() * 4096 + 0.5) + core.baseline
    streams = core.run(adc=codes.astype(int))
    output = streams["waveform"][core.latency :].reshape(padded.shape)[:, guard:-guard] / 4096
    amplitude = None
    coverage = np.nan
    if "amplitude" in streams:
        amplitude = streams["amplitude"][core.latency :].reshape(padded.shape)[:, guard:-guard] / 4096
        band = streams["uncertainty"][core.latency :].reshape(padded.shape)[:, guard:-guard] / 4096
        active = target > 0.05
        if active.any():
            coverage = np.mean(abs(output - target)[active] <= band[active])
    hardware = core._peak_words(words=streams)
    selected = hardware["valid"]
    rows, indices = np.divmod(hardware["index"][selected].astype(int), padded.shape[1])
    indices -= guard
    offsets = hardware["offset_q12"][selected] / 4096
    levels = hardware["height"][selected] / 4096
    timing = joint = extras = hardware_joint = 0
    contrasts = np.minimum(0.2, 0.5 * _noise_rms(values=signal))
    bias = squared = matched = 0
    for i, values in enumerate(output):
        peaks, positions, estimates = _read_peaks(values=values, height=0.2, prominence=contrasts[i], interpolate=True)
        if amplitude is not None:
            estimates = amplitude[i, peaks]
        valid = heights[i] > 0
        within = (rows == i) & (indices >= 0) & (indices < 128)
        matches, predicted = _match_peaks(centers[i, valid], indices[within] + offsets[within], 2)
        if len(matches) == within.sum() == valid.sum():
            hardware_joint += int(np.all(abs(levels[within][predicted] / heights[i, valid][matches] - 1) <= 0.1))
        expected, found = _match_peaks(centers[i, valid], positions, 2)
        extras += len(positions) - len(found)
        matched += len(found)
        bias += np.sum(estimates[found] / heights[i, valid][expected] - 1)
        squared += np.sum((positions[found] - centers[i, valid][expected]) ** 2)
        if len(found) == len(peaks) == valid.sum():
            timing += 1
            joint += int(np.all(abs(estimates[found] / heights[i, valid][expected] - 1) <= 0.1))
    return dict(
        model=core.model,
        gap=gap,
        width=width,
        configured=core.sigma,
        noise=noise,
        weak=weak,
        trials=trials,
        timing=timing / trials,
        joint=joint / trials,
        hardware_joint=hardware_joint / trials,
        height_bias=bias / matched if matched else np.nan,
        timing_rmse=np.sqrt(squared / matched) if matched else np.nan,
        extras=extras,
        rmse=np.sqrt(np.mean((output - target) ** 2)),
        coverage=coverage,
        latency=core.latency,
        products=core.resources["nonzero_products"],
    )


@dataclass(frozen=True, kw_only=True)
class Study:
    """Synthetic validation results and the highest scoring feasible configuration."""

    results: pd.DataFrame
    best_model: WaveformV3

    def plot_pareto(self):
        """Show recovery against structural cost and mark the efficient frontier."""
        import matplotlib.pyplot as plt

        figure, axis = plt.subplots(layout="constrained")
        scores = self.results.groupby("candidate")[["products", "hardware_joint"]].mean().sort_values("products")
        axis.scatter(scores.products, scores.hardware_joint)
        frontier = scores.groupby("products").hardware_joint.max().cummax()
        axis.step(frontier.index, frontier, where="post")
        axis.set(xlabel="Nonzero products", ylabel="Mean FPGA joint success", ylim=(0, 1.05))
        return figure

    def plot_resolution(self):
        """Show joint success versus separation at calibrated width."""
        selected = self.results[self.results.error == 0]
        axis = selected.pivot(index="gap", columns="candidate", values="hardware_joint").plot(marker="o", ylim=(0, 1.05), xlabel="Separation (samples)", ylabel="FPGA joint success")
        return axis.figure

    def plot_robustness(self):
        """Show recovery at fixed separation under response-width drift."""
        selected = self.results[np.isclose(self.results.gap, 1.6 * self.best_model.sigma)]
        axis = selected.pivot(index="error", columns="candidate", values="hardware_joint").plot(marker="o", ylim=(0, 1.05), xlabel="Relative change in true width", ylabel="FPGA joint success")
        return axis.figure


@dataclass(frozen=True, kw_only=True)
class Optimizer:
    """Screen V3 and V4 quantization and pruning variants against a calibration and FPGA limits."""

    calibration: Calibration
    constraints: Constraints = Constraints()

    def run(self, *, trials=64, seed=35091, generations=("v3", "v4")):
        """Rank feasible candidates on paired synthetic trials per condition.

        Returns
        -------
        Study
            Selection scores on synthetic validation data. Use independent
            acquisitions to assess experimental performance.
        """
        if type(trials) is not int or trials < 1:
            raise ValueError("Provide a positive trial count.")
        rows = []
        models = {}
        if not generations or not set(generations) <= {"v3", "v4"}:
            raise ValueError("Choose V3 or V4.")
        for generation, profile in ((generation, profile) for generation in generations for profile in ("nano", "standard", "precision")):
            family = WaveformV4 if generation == "v4" else WaveformV3
            base = family.from_calibration(calibration=self.calibration, profile=profile)
            for bits, cutoff, arithmetic in ((8, 0, "uniform"), (7, 0, "mixed"), (8, 1, "uniform"), (8, 0, "shift")):
                model = replace(base, arithmetic=arithmetic, weight_bits=bits, prune=cutoff, clock_frequency=self.constraints.clock_frequency)
                try:
                    core = model.to_fpga()
                except DisconnectedLayer:
                    continue
                if core.latency > self.constraints.max_latency or core.resources["nonzero_products"] > self.constraints.max_multipliers:
                    continue
                name = f"{generation}-{profile} {arithmetic} {bits}b p{cutoff}"
                models[name] = model
                for gap, error in ((0.8, 0), (1.2, 0), (1.6, 0), (2, 0), (1.6, -0.1), (1.6, 0.1)):
                    metrics = evaluate(core=core, width=model.sigma * (1 + error), noise=core.noise_ratio, gap=model.sigma * gap, trials=trials, seed=seed)
                    rows.append(dict(candidate=name, error=error, **metrics))
        if not rows:
            raise ValueError("No feasible profile under the supplied limits.")
        results = pd.DataFrame(rows)
        ranking = results.groupby("candidate")[["hardware_joint", "rmse", "products"]].mean().sort_values(["hardware_joint", "rmse", "products"], ascending=[False, True, True])
        return Study(results=results, best_model=models[ranking.index[0]])

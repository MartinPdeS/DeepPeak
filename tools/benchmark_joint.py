"""Generate paired, fixed-truth recovery and precision tables for isolated clusters."""

import argparse
from pathlib import Path
from time import perf_counter
import numpy as np
import pandas as pd
import DeepPeak as dp
from DeepPeak.benchmarking import _match_peaks

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--check-count", action="store_true")
parser.add_argument("--trials", type=int, default=128)
parser.add_argument("--output", type=Path, default=Path("joint-study"))
parser.add_argument("--seed", type=int, default=895345)
args = parser.parse_args()
args.output.mkdir(exist_ok=True, parents=True)
grid = np.arange(128)
rows = []
parameters = []
for gap, ratio, width, noise in [(gap, ratio, 5, 0.035) for ratio in (0.7, 0.25) for gap in (4, 6, 8, 10)] + [(8, 0.7, 4.75, 0.035), (8, 0.7, 5.25, 0.035), (8, 0.7, 5, 0.015), (8, 0.7, 5, 0.06), (0, 0.7, 5, 0.035)]:
    times = np.array([64 - gap / 2, 64 + gap / 2]) if gap else np.array([64.0])
    heights = np.array([[1.0, ratio], [0.3, 1.0]])[:, : len(times)]
    mean = heights @ np.exp(-0.5 * ((grid - times[:, None]) / width) ** 2)
    settings = dict(gap=gap, ratio=ratio, width=width, noise=noise)
    draws = np.random.default_rng([args.seed, gap, round(ratio * 100), round(width * 100), round(noise * 1000)]).normal(0, noise, (args.trials, 2, 128))
    models = {
        "Joint": dp.models.Joint(noise_std=noise, check_count=args.check_count),
        "Dual": dp.models.Joint(noise_std=noise, check_count=args.check_count),
        "Reference": dp.models.Reference(noise_std=noise),
        "Scientific": dp.models.Scientific(response="gaussian", noise_std=noise),
        "Sparse": dp.models.Sparse(sigma=5, noise_std=noise),
    }
    for name, model in models.items():
        errors = []
        matches = extras = hits = correct = timed = covered = 0
        start = perf_counter()
        for draw in draws:
            traces = tuple(dp.Trace(signal=row, sampling_rate=1e6) for row in mean + draw)
            result = model.deconvolve(traces if name == "Dual" else traces[0])
            if name in ("Sparse", "Scientific"):
                events = result.refine_doublets().events if name == "Scientific" else result.events
                positions, levels = events.positions, events.heights
            else:
                positions, levels = result.times, result.heights[0]
            accepted, _ = _match_peaks(times, positions, 2)
            matches += len(accepted)
            extras += len(positions) - len(accepted)
            if len(positions) == len(times):
                correct += 1
                error = np.r_[positions - times, levels - heights[0]]
                errors.append(error)
                timed += int(np.all(abs(positions - times) <= 2))
                hits += int(np.all(abs(error) <= np.r_[np.full(len(times), 2.0), 0.1 * heights[0]]))
                if name in ("Joint", "Dual", "Reference"):
                    covered += int(np.all(abs(error) <= 1.96 * result.cramer_rao[: len(error)]))
        elapsed = perf_counter() - start
        total = len(times) * args.trials
        rows.append(
            dict(
                **settings,
                model=name,
                check_count=args.check_count,
                trials=args.trials,
                correct=correct,
                timed=timed,
                hits=hits,
                recovery=hits / args.trials,
                precision=matches / max(matches + extras, 1),
                recall=matches / total,
                extra=extras,
                missed=total - matches,
                ms=1000 * elapsed / args.trials,
                all_inside_196=covered / correct if correct and name in ("Joint", "Dual", "Reference") else np.nan,
            )
        )
        if correct > 1 and gap and width == 5:
            if name == "Dual":
                oracle = model.deconvolve(tuple(dp.Trace(signal=row) for row in mean), count=2)
                bound = oracle.cramer_rao[:4]
            else:
                bound = dp.metrics.gaussian_bounds(samples=grid, centers=times, heights=heights[0], sigma=5, noise_std=noise)["std"]
            for column, values in enumerate(np.array(errors).T):
                parameters.append(dict(**settings, model=name, parameter=["t1", "t2", "A1", "A2"][column], n=correct, bias=values.mean(), sd=values.std(ddof=1), bound=bound[column], rmse=np.sqrt(np.mean(values**2)), sd_ratio=values.std(ddof=1) / bound[column]))
        print(settings, name, hits, correct, elapsed, flush=True)
    pd.DataFrame(rows).to_csv(args.output / "recovery.csv", index=False)
    pd.DataFrame(parameters).to_csv(args.output / "precision.csv", index=False)

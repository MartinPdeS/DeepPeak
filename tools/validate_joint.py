"""Audit out-of-sample count probabilities and simultaneous intervals."""

import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import DeepPeak as dp

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--check-count", action="store_true")
parser.add_argument("--trials", type=int, default=256)
parser.add_argument("--output", type=Path, default=Path("joint-study"))
args = parser.parse_args()
args.output.mkdir(parents=True, exist_ok=True)
grid = np.arange(128)
model = dp.models.Joint(noise_std=0.035, check_count=args.check_count)
rows = []
calibration = None
for phase in ("calibrate", "test"):
    records = []
    rng = np.random.default_rng(81473 if phase == "calibrate" else 81474)
    for count in [2] if phase == "calibrate" else range(5):
        for _ in range(args.trials):
            times = np.cumsum(rng.uniform(3, 9, count))
            if count:
                times += 64 + rng.uniform(-2, 2) - (times[0] + times[-1]) / 2
            heights = rng.uniform(0.45, 1.3, (1, count))
            observed = np.exp(-0.5 * ((grid[:, None] - times) / 5) ** 2) @ heights[0] + rng.normal(0, 0.035, len(grid))
            result = model.deconvolve(dp.Trace(signal=observed))
            predicted = len(result.times)
            covered = np.nan
            if count == predicted == 2:
                if phase == "calibrate":
                    records.append((result, times, heights))
                else:
                    error = np.r_[result.times - times, result.heights[0] - heights[0]]
                    covered = float(np.all(abs(error) <= calibration.radii(result=result)))
            if phase == "test":
                probabilities = result.count_probabilities
                rows.append(dict(count=count, selected=predicted, neural=int(np.argmax(probabilities)), confidence=probabilities.max(), brier=np.sum((np.eye(5)[count] - probabilities) ** 2), covered=covered, converged=result.converged, boundary=result.boundary))
    if phase == "calibrate":
        calibration = dp.IntervalCalibration.fit(records=records)
        print(calibration, flush=True)
table = pd.DataFrame(rows)
table.to_csv(args.output / "validation.csv", index=False)
print(pd.crosstab(table["count"], table.selected))
print("neural accuracy", np.mean(table["count"] == table.neural), "selected accuracy", np.mean(table["count"] == table.selected), "mean Brier", table.brier.mean(), "coverage", table.covered.mean(), table.covered.count())

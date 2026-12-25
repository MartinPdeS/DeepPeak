"""Measure failure flags and exact doublet recovery under paired acquisition shifts."""

import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import DeepPeak as dp

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--trials", type=int, default=128)
parser.add_argument("--output", type=Path, default=Path("joint-study"))
args = parser.parse_args()
args.output.mkdir(exist_ok=True, parents=True)
rng = np.random.default_rng(81501)
grid = np.arange(128)
times = np.array([60.0, 68.0])
heights = np.array([1.0, 0.7])
clean = np.exp(-0.5 * ((grid[:, None] - times) / 5) ** 2) @ heights
model = dp.models.Joint(noise_std=0.035)
recalibrated = dp.models.Joint(noise_std=0.035, sigma=5.25)
rows = []
for trial in range(args.trials):
    noise = rng.normal(0, 0.035, len(grid) + 1)
    measured = clean + noise[1:]
    cases = {"white": measured, "colored": clean + (noise[1:] + noise[:-1]) / np.sqrt(2), "clipped": np.minimum(measured, 1.0), "coarse_adc": np.round(measured * 16) / 16, "drift": measured + 0.001 * (grid - 64), "wider": np.exp(-0.5 * ((grid[:, None] - times) / 5.25) ** 2) @ heights + noise[1:]}
    cases["recalibrated"] = cases["wider"]
    for case, signal in cases.items():
        result = (recalibrated if case == "recalibrated" else model).deconvolve(dp.Trace(signal=signal))
        success = len(result.times) == 2 and np.all(abs(result.times - times) <= 2) and np.all(abs(result.heights[0] / heights - 1) <= 0.1)
        rows.append(dict(trial=trial, condition=case, success=success, flag=result.diagnostics["review"], count=len(result.times)))
table = pd.DataFrame(rows)
table.to_csv(args.output / "stress.csv", index=False)
paired = table.pivot(index="trial", columns="condition", values="success").astype(float)
changes = paired.subtract(paired.white, axis=0)
print(pd.DataFrame(dict(recovery=paired.mean(), review=table.groupby("condition").flag.mean(), change=changes.mean(), paired_se=changes.sem())))

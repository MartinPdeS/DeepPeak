"""Reproduce the doublet calibration and independent noise-dependent resolution study."""

import argparse
import numpy as np
import pandas as pd
from DeepPeak._doublet import CALIBRATION, trials

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--backend", choices=["numpy", "mlx"], default="numpy")
parser.add_argument("--output", default="doublets.csv")
parser.add_argument("--trials", type=int, default=512)
parser.add_argument("--width-check", action="store_true", help="Hold the calibration at five samples while varying the true width.")
args = parser.parse_args()
if args.trials < 1:
    parser.error("Choose a positive number of trials.")
if args.width_check:
    shifted = pd.DataFrame(dict(width=width, **row) for width in (4.5, 5.0, 5.5) for row in trials(noise=0.035, gap=8, weak=False, count=args.trials, seed=823241, backend=args.backend, width=width))
    shifted["coverage"] = (shifted.score <= CALIBRATION).where(shifted.selected)
    shifted.to_csv(args.output, index=False)
    print(shifted.groupby("width")[["original", "refined", "selected", "coverage"]].mean().round(4).to_string())
    raise SystemExit
rows = []
for split, seed, count in [("calibration", 634019, 256), ("test", 974561, args.trials)]:
    for noise in [0.015, 0.035, 0.06]:
        for gap, weak in [(4, False), (6, False), (8, False), (10, False), (12, False), (8, True)]:
            rows.extend(dict(split=split, **row) for row in trials(noise=noise, gap=gap, weak=weak, count=count, seed=seed, backend=args.backend))
            print(split, noise, gap, weak, flush=True)
    data = pd.DataFrame(rows)
    data.to_csv(args.output, index=False)
    if split == "calibration":
        scores = np.sort(data.score.dropna())
        factor = scores[int(np.ceil(0.9 * (len(scores) + 1))) - 1]
        print("Calibration factor", factor, flush=True)
data = data[data.split == "test"].copy()
data["coverage"] = (data.score <= factor).where(data.selected)
print(data.groupby(["noise", "weak", "gap"])[["original", "refined", "original_mae", "refined_mae", "selected", "coverage"]].mean().round(4).to_string())

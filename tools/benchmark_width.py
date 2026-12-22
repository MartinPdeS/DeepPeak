"""Measure single-pulse splitting and doublet recovery under width mismatch."""

import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from DeepPeak import detectors, kernels

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trials", type=int, default=100)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.trials < 1:
        parser.error("Choose at least one trace.")
    axis = np.arange(128)
    rows = []
    for width in (3.0, 4.0, 5.0, 6.0, 7.0):
        # Simulate calibration recordings independently of every test trace.
        reference_rng = np.random.default_rng(92100 + int(width))
        peaks = reference_rng.uniform(40, 88, (25, 1))
        references = reference_rng.uniform(0.6, 1.4, (25, 1)) * np.exp(-0.5 * ((axis - peaks) / width) ** 2) + reference_rng.normal(0, 0.035, (25, 128))
        calibrated = kernels.Gaussian.from_isolated(signals=references)
        methods = {
            "fixed": detectors.NeuralDeconvolution(),
            "adaptive": detectors.NeuralDeconvolution(width_mode="adaptive"),
            "calibrated": detectors.NeuralDeconvolution(kernel=calibrated),
        }
        scenarios = [("single", 0), ("doublet", 6), ("doublet", 8), ("doublet", 10)]
        if width == 6:
            scenarios.append(("previous_control", 0))
        for scenario, gap in scenarios:
            seed = 8239 if scenario == "previous_control" else 93200 + int(width) * 100 + gap
            rng = np.random.default_rng(seed)
            traces = []
            for _ in range(args.trials):
                if gap:
                    centers = rng.uniform(40, 88) + np.array([-gap / 2, gap / 2])
                    heights = np.array([1.0, 0.7])
                else:
                    centers = rng.uniform(30, 98, 1)
                    heights = rng.uniform(0.35, 1.7, 1)
                clean = (heights[:, None] * np.exp(-0.5 * ((axis - centers[:, None]) / width) ** 2)).sum(axis=0)
                traces.append((clean + rng.normal(0, 0.035, len(axis)), centers, heights))
            for name, method in methods.items():
                exact = overcounts = undercounts = flagged = clear = 0
                width_errors = []
                height_errors = []
                for signal, truth, heights in traces:
                    events = method.detect(signal)
                    overcounts += int(len(events) > len(truth))
                    undercounts += int(len(events) < len(truth))
                    flagged += int(events.ambiguous.any())
                    if len(events) == len(truth) and np.all(abs(events.positions - truth) <= 2):
                        exact += 1
                        clear += int(not events.ambiguous.any())
                        width_errors.extend(abs(events.widths - width))
                        height_errors.extend(abs(events.heights - heights))
                rows.append(
                    dict(
                        scenario=scenario,
                        seed=seed,
                        true_sigma=width,
                        supplied_sigma=method.kernel.sigma,
                        gap=gap,
                        method=name,
                        traces=args.trials,
                        exact=exact,
                        overcount=overcounts,
                        undercount=undercounts,
                        flagged=flagged,
                        unflagged_exact=clear,
                        width_mae=np.mean(width_errors) if width_errors else None,
                        height_mae=np.mean(height_errors) if height_errors else None,
                    )
                )
            print(width, scenario, gap, [row["exact"] for row in rows[-3:]], flush=True)
    pd.DataFrame(rows).to_csv(args.output, index=False, float_format="%.6f")

"""Measure exact recovery, false splitting and parameter errors on independent trials."""

import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from DeepPeak import detectors, kernels
from DeepPeak.benchmarking import _match_peaks


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--trials", type=int, default=100)
    parser.add_argument("--weights", type=Path, help="Directory containing exported inverse-*.npz files.")
    args = parser.parse_args()
    if args.trials < 1:
        parser.error("Choose at least one trace.")
    methods = {
        "sparse": detectors.Sparse(kernel=kernels.Gaussian(sigma=5.0)),
        "compact_fusion": detectors.Compact(sparse=True),
    }
    for name in ("unrolled_raw", "unrolled", "unet", "set"):
        architecture = name.removesuffix("_raw")
        path = args.weights / f"inverse-{architecture}.npz" if args.weights else None
        methods[name] = detectors.NeuralDeconvolution(model=architecture, refine=name != "unrolled_raw", path=path)
    rows = []
    for scenario, gaps, seed in [
        ("doublet", range(2, 19), 814),
        ("blank", [0], 8233),
        ("single", [0], 8234),
        ("broad_single", [0], 8235),
        ("random_doublet", [0], 8236),
        ("triplet", [0], 8237),
        ("shifted", [4, 6, 8], 8238),
        ("confirmation", [4, 6, 8], 98403),
        ("wide_check", [0], 8239),
        ("tall_single", [0], 8240),
    ]:
        rng = np.random.default_rng(seed)
        for gap in gaps:
            traces = []
            for _ in range(args.trials):
                sigma = 5.0
                centers = 64 + np.array([-gap / 2, gap / 2])
                heights = np.array([1.0, 0.7])
                length = 128
                noise = 0.035
                if scenario in ("shifted", "confirmation"):
                    centers += rng.uniform(-20, 20)
                if scenario == "blank":
                    centers = heights = np.array([])
                if scenario in ("single", "broad_single", "wide_check", "tall_single"):
                    centers = rng.uniform(30, 98, 1)
                    heights = rng.uniform(0.35, 1.7, 1)
                    if scenario == "tall_single":
                        heights[:] = 1.7
                    if scenario in ("broad_single", "wide_check"):
                        sigma = 6.0
                if scenario in ("random_doublet", "triplet"):
                    sigma = rng.uniform(2, 20)
                    length = int(26 * sigma)
                    count = 2 if scenario == "random_doublet" else 3
                    centers = 12 * sigma + rng.uniform(-2, 2) * sigma + np.arange(count) * rng.uniform(0.8, 3) * sigma
                    heights = rng.uniform(0.35, 1.35, count)
                    noise = rng.uniform(0.01, 0.12)
                clean = (heights[:, None] * np.exp(-0.5 * ((np.arange(length) - centers[:, None]) / sigma) ** 2)).sum(axis=0)
                traces.append((clean + rng.normal(0, noise, length), centers, heights, sigma))
            summary = {}
            for name, detector in methods.items():
                if name == "compact_fusion" and scenario in ("random_doublet", "triplet"):
                    continue
                matches = exact = predicted = expected = extra = ambiguous = unflagged_extra = unflagged_exact = 0
                timing = []
                amplitudes = []
                for signal, truth, heights, sigma in traces:
                    supplied = 5.0 if scenario in ("broad_single", "wide_check") else sigma
                    if name != "compact_fusion":
                        detector.kernel = kernels.Gaussian(sigma=supplied)
                    events = detector.detect(signal)
                    left, right = _match_peaks(truth, events.positions, 0.4 * supplied)
                    matches += len(left)
                    expected += len(truth)
                    predicted += len(events)
                    exact += int(len(left) == len(events) == len(truth))
                    extra += int(len(events) > len(truth))
                    ambiguous += int(events.ambiguous.any())
                    if not events.ambiguous.any():
                        unflagged_extra += int(len(events) > len(truth))
                        unflagged_exact += int(len(left) == len(events) == len(truth))
                    timing.extend(abs(events.positions[right] - truth[left]))
                    amplitudes.extend(abs(events.heights[right] - heights[left]))
                summary[name] = exact
                rows.append(
                    dict(
                        scenario=scenario,
                        gap=gap,
                        method=name,
                        traces=args.trials,
                        exact=exact,
                        overcount=extra,
                        flagged=ambiguous,
                        unflagged_overcount=unflagged_extra,
                        unflagged_exact=unflagged_exact,
                        matched=matches,
                        predicted=predicted,
                        truth=expected,
                        f1=2 * matches / (expected + predicted) if expected else None,
                        timing_mae_samples=np.mean(timing) if timing else None,
                        height_mae=np.mean(amplitudes) if amplitudes else None,
                    )
                )
            print(scenario, gap, summary, flush=True)
    pd.DataFrame(rows).to_csv(args.output, index=False, float_format="%.6f")

"""Measure direct waveform error and separate event readout on paired synthetic trials."""

import argparse
import numpy as np
import pandas as pd
import DeepPeak as dp
from DeepPeak.benchmarking import _match_peaks
from DeepPeak.study import _trials

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--backend", choices=("mlx", "numpy"), default="numpy")
parser.add_argument("--trials", type=int, default=512)
parser.add_argument("--response", choices=("adaptive", "gaussian"), default="adaptive")
parser.add_argument("--seed", type=int, default=835119)
args = parser.parse_args()
rows = []
for gap, configured, weak, noise in [(gap, 5, False, 0.035) for gap in (-1, 0, 4, 6, 8, 10)] + [(8, 4.5, False, 0.035), (8, 5.5, False, 0.035), (8, 5, True, 0.035), (8, 5, False, 0.06)]:
    model = dp.models.Scientific(sigma=configured, noise_std=noise, backend=args.backend, response=args.response)
    centers, heights, signal, target = _trials(width=5, noise=noise, gap=gap, trials=args.trials, seed=args.seed, weak=weak, target_ratio=model.target_ratio)
    guard = 48
    padded = np.pad(signal, ((0, 0), (guard, guard)))
    result = model.deconvolve(dp.Trace(signal=padded.ravel(), sampling_rate=1e6))
    events = result.events
    timing = joint = extras = 0
    for index, truth in enumerate(centers):
        positions = events.positions - index * padded.shape[1] - guard
        inside = (positions >= 0) & (positions < signal.shape[1])
        valid = heights[index] > 0
        expected, found = _match_peaks(truth[valid], positions[inside], 2)
        extras += int(inside.sum() - len(found))
        if len(found) == valid.sum() == inside.sum():
            timing += 1
            joint += int(np.all(abs(events.amplitudes[inside][found] / heights[index, valid][expected] - 1) <= 0.1))
    initial, output, band = [values.reshape(padded.shape)[:, guard:-guard] for values in (result.initial, result.output, result.uncertainty)]
    active = target > 0.05
    rows.append(
        dict(
            gap=gap,
            configured=configured,
            weak=weak,
            noise=noise,
            trials=args.trials,
            timing=timing / args.trials,
            joint=joint / args.trials,
            extras=extras,
            initial_rmse=np.mean((initial - target) ** 2) ** 0.5,
            rmse=np.mean((output - target) ** 2) ** 0.5,
            coverage=np.mean(abs(output - target)[active] <= band[active]) if active.any() else np.nan,
        )
    )
print(pd.DataFrame(rows).to_csv(index=False, float_format="%.6f"), end="")

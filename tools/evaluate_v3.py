"""Reproduce the installed waveform leaderboard or check it for regressions."""

import argparse
from pathlib import Path
import pandas as pd
from DeepPeak.fpga import Pipeline, available_models
from DeepPeak.study import evaluate, leaderboard

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--check", action="store_true")
args = parser.parse_args()
rows = []
for name in available_models():
    if name == "unrolled":
        continue
    for gap, error, noise, weak in [(gap, 0, 0.035, False) for gap in (-1, 0, 4, 6, 8, 10)] + [(8, -0.1, 0.035, False), (8, 0.1, 0.035, False), (8, 0, 0.035, True), (8, 0, 0.06, False)]:
        if name == "waveform" and error:
            continue
        core = Pipeline(model=name, sigma=None if name == "waveform" else 5 * (1 + error), noise_ratio=noise if name.startswith("v3-") else None)
        rows.append(evaluate(core=core, width=5, noise=noise, gap=gap, trials=512, seed=835119, weak=weak))
    if name.startswith("v3-"):
        for width in (3, 4, 6, 7, 8, 10, 12):
            core = Pipeline(model=name, sigma=width, noise_ratio=0.035)
            for gap in (0, width * 1.6):
                rows.append(evaluate(core=core, width=width, noise=0.035, gap=gap, trials=512, seed=571026, weak=False))
    print(name, flush=True)
results = pd.DataFrame(rows)
if args.check:
    pd.testing.assert_frame_equal(results, leaderboard(), check_dtype=False, atol=1e-7, rtol=1e-7)
else:
    results.to_csv(Path(__file__).resolve().parents[1] / "DeepPeak/weights/leaderboard.csv", index=False, float_format="%.9g")

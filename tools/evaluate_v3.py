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
        core = Pipeline(model=name, sigma=None if name == "waveform" else 5 * (1 + error), noise_ratio=noise if name.startswith(("v3-", "v4-")) else None)
        rows.append(evaluate(core=core, width=5, noise=noise, gap=gap, trials=512, seed=835119, weak=weak))
    if name.startswith(("v3-", "v4-")):
        for width in (3, 4, 6, 7, 8, 10, 12):
            core = Pipeline(model=name, sigma=width, noise_ratio=0.035)
            for gap in (0, width * 1.6):
                rows.append(evaluate(core=core, width=width, noise=0.035, gap=gap, trials=512, seed=571026, weak=False))
    print(name, flush=True)
results = pd.DataFrame(rows)
cards = [
    "Waveform model cards",
    "====================",
    "",
    "Each entry summarizes 512 trials per condition at five samples per input σ.",
    "The nominal separation is eight samples with 0.035 RMS white noise.",
    "Joint success requires no missing or extra events, timing within two",
    "samples and both heights within 10%. Intervals are 95% Wilson intervals.",
    "Timing RMSE and relative height bias use matched detections only.",
    "The weak condition sets the second height to one quarter of the first.",
    "Each model uses its own target width. V3 and V4 use a learned height head.",
    "Raw counts of extra detections on singles measure false splits.",
    "The resolution column uses the smallest tested separation reaching 80% joint",
    "success. All scores are synthetic. Products count nonzero coefficients,",
    "and latency covers the waveform alone. See :doc:`waveform_v4` for training restrictions.",
    "",
]
for name, rows in results.groupby("model"):
    nominal = rows[(rows.width == 5) & (rows.noise == 0.035) & (rows.configured.fillna(5) == 5)]
    routine = nominal[~nominal.weak]
    pair = routine[routine.gap == 8].iloc[0]
    probability = pair.joint
    center = (pair.trials * probability + 1.96**2 / 2) / (pair.trials + 1.96**2)
    radius = 1.96 * (pair.trials * probability * (1 - probability) + 1.96**2 / 4) ** 0.5 / (pair.trials + 1.96**2)
    resolved = routine[(routine.gap > 0) & (routine.joint >= 0.8)].gap
    resolution = f"{resolved.min():g} samples" if len(resolved) else "unreached"
    coverage = f"{pair.coverage:.1%}" if pd.notna(pair.coverage) else "unavailable"
    cards.extend(
        [
            name,
            "-" * len(name),
            "",
            f"* **Joint recovery** {probability:.1%} ({center - radius:.1%} to {center + radius:.1%}).",
            f"* **Weak neighbour** {nominal[nominal.weak].joint.item():.1%}. **Resolution** {resolution}.",
            f"* **Waveform RMSE** {pair.rmse:.4f} reference heights. **Timing RMSE** {pair.timing_rmse:.3f} samples.",
            f"* **Height bias** {pair.height_bias:+.1%}. **Active sample coverage** {coverage}.",
            f"* **False splits** {routine[routine.gap == 0].extras.item()} extra events.",
            f"* **FPGA** {pair.products} products, {pair.latency} clocks and {pair.hardware_joint:.1%} joint recovery.",
            "",
        ]
    )
card_file = Path(__file__).resolve().parents[1] / "docs/source/waveform_cards.rst"
content = "\n".join(cards)
if args.check:
    if card_file.read_text() != content:
        raise ValueError("Regenerate waveform model cards.")
    pd.testing.assert_frame_equal(results, leaderboard(), check_dtype=False, atol=1e-7, rtol=1e-7)
else:
    card_file.write_text(content)
    results.to_csv(Path(__file__).resolve().parents[1] / "DeepPeak/weights/leaderboard.csv", index=False, float_format="%.9g")

"""Compare trained and pretrained waveform networks on stable synthetic instruments."""

import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from TypedUnit import ureg
import DeepPeak as dp
from DeepPeak.detection.width import fit_gaussians

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--trials", type=int, default=256)
parser.add_argument("--backend", choices=("mlx", "numpy"), default="numpy")
parser.add_argument("--output", type=Path, default=Path("instrument.csv"))
parser.add_argument("--save-models", action="store_true")
args = parser.parse_args()
if args.trials < 1:
    parser.error("Use positive trials.")
rows = []
for shape, left, right in [("asymmetric", 4.0, 6.5), ("gaussian", 5.0, 5.0)]:
    # Separate streams for isolated controls and the test acquisition.
    controls = np.random.default_rng(954838)
    test = np.random.default_rng(665284)
    grid = np.arange(128)
    offsets = grid - 64
    ideal = np.exp(-0.5 * (offsets / np.where(offsets < 0, left, right)) ** 2)
    reference = fit_gaussians(samples=grid, observed=ideal, centers=np.array([64]), sigma=5, bounds=(2, 10))
    alignment = reference.x[0] - 64
    coordinate = np.arange(12800) % 100 - 50 - np.repeat(controls.uniform(-0.5, 0.5, 128), 100)
    control_signal = 3 + np.repeat(controls.uniform(90, 160, 128), 100) * np.exp(-0.5 * (coordinate / np.where(coordinate < 0, left, right)) ** 2) + controls.normal(0, 3, len(coordinate))
    instrument = dp.Instrument.from_trace(trace=dp.Trace(signal=control_signal * ureg.mV, sampling_rate=2 * ureg.MHz))
    trained = instrument.train(n_signals=1_000_000)
    if args.save_models:
        trained.save(args.output.with_name(shape + ".npz"))
    models = [trained] + [dp.models.Scientific.from_calibration(calibration=instrument.calibration, response=response, backend=args.backend) for response in ("adaptive", "gaussian")]
    for gap, weak in [(-1, False), (0, False), (4, False), (6, False), (8, False), (10, False), (8, True)]:
        count = 0 if gap < 0 else 1 if gap == 0 else 2
        times = test.uniform(58, 70, (args.trials, 1)) + np.array([-gap / 2, gap / 2])
        heights = test.uniform(68, 190, (args.trials, 2))
        heights[:, count:] = 0
        if weak:
            heights[:, 1] = heights[:, 0] * 0.25
        delta = grid[None, :, None] - times[:, None, :]
        measurement = np.sum(heights[:, None] * np.exp(-0.5 * (delta / np.where(delta < 0, left, right)) ** 2), axis=2) + 3 + test.normal(0, 3, (args.trials, 128))
        target = np.sum(heights[:, None] * np.exp(-0.5 * ((delta - alignment) / (0.26 * trained.sigma)) ** 2), axis=2)
        padded = np.pad(measurement, ((0, 0), (48, 48)), constant_values=3)
        trace = dp.Trace(signal=padded.ravel() * ureg.mV, sampling_rate=2 * ureg.MHz)
        for model in models:
            result = model.deconvolve(trace)
            events = result.events
            amplitudes = events.amplitudes.m_as("mV")
            waveform = result.deconvolved.m_as("mV").reshape(padded.shape)[:, 48:-48]
            for i, truth in enumerate(times):
                start = i * padded.shape[1] + 48
                inside = (events.positions >= start) & (events.positions < start + 128)
                timing = inside.sum() == count and np.all(abs(events.positions[inside] - start - truth[:count] - alignment) <= 2)
                joint = timing and np.all(abs(amplitudes[inside] / heights[i, :count] - 1) <= 0.1)
                rows.append(dict(shape=shape, gap=gap, weak=weak, model=model.name, trial=i, timing=timing, joint=joint, mse_mv2=np.mean((waveform[i] - target[i]) ** 2)))
        print(shape, gap, weak, flush=True)
data = pd.DataFrame(rows)
data.to_csv(args.output, index=False)
summary = data.groupby(["shape", "weak", "gap", "model"])[["timing", "joint", "mse_mv2"]].mean()
summary["rmse_mv"] = np.sqrt(summary.pop("mse_mv2"))
print(summary.round(4).to_string())

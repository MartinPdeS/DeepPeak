"""Evaluate the frozen integer pipeline on held-out Gaussian pulse streams."""

import argparse
import csv
import sys
import numpy as np
from DeepPeak.benchmarking import _match_peaks
from DeepPeak.fpga import Pipeline


if __name__ == "__main__":
    rng = np.random.default_rng(1820)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spacing", type=int, default=6)
    pipeline = Pipeline(spacing=parser.parse_args().spacing)
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(["Sigma (ticks)", "Input", "Windows", "Events", "Matches", "Exact (%)", "Time MAE (ticks)", "Height MAE (counts)", "Sigma MAE (ticks)"])
    length = 384
    total = 128
    for sigma in (21, 27, 34):
        for gap in (None, 0, 24, 36, 48, 60, 72, 84, 96):
            count = 0 if gap is None else 1 if gap == 0 else 2
            centers = rng.uniform(180, 204, (total, 1)) + (gap or 0) * np.array([-0.5, 0.5])[:count]
            heights = rng.uniform(0.4, 1.35, (total, count))
            pulses = heights[..., None] * np.exp(-0.5 * ((np.arange(length) - centers[..., None]) / sigma) ** 2)
            noise = rng.normal(size=(total, length)) * rng.uniform(0.01, 0.07, (total, 1))
            signal = pulses.sum(axis=1) + noise
            output = pipeline.run(adc=np.rint(4096 * signal.ravel()).astype(int))
            rows, ticks = np.divmod(output["index"][output["event"]], length)
            positions = ticks + output["offset"][output["event"]] * pipeline.spacing / 4096
            amplitudes = output["height"][output["event"]]
            widths = output["width"][output["event"]] * 4 * pipeline.spacing / 4096
            errors = []
            exact = 0
            for row, truth in enumerate(centers):
                selected = np.flatnonzero(rows == row)
                expected, observed = _match_peaks(truth, positions[selected], 12)
                exact += int(len(expected) == count == len(selected))
                for i, j in zip(expected, selected[observed]):
                    errors.append([truth[i] - positions[j], 4096 * heights[row, i] - amplitudes[j], sigma - widths[j]])
            means = np.mean(np.abs(errors), axis=0).round(2) if errors else ["-"] * 3
            writer.writerow([sigma, gap or ("single" if count else "blank"), total, len(rows), len(errors), round(100 * exact / total, 1), *means])

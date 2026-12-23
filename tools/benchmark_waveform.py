"""Measure waveform fidelity and downstream peak recovery on held-out traces."""

import csv
import sys
import numpy as np
from scipy.signal import find_peaks
import DeepPeak as dp
from DeepPeak.benchmarking import _match_peaks

if __name__ == "__main__":
    rng = np.random.default_rng(43315)
    trials = 100
    samples = np.arange(128)
    detectors = {
        name: dp.detectors.NeuralDeconvolution(model=name, refine=False) for name in ("unrolled", "unet", "set")
    }
    conditioned = {model.name: model for model in (dp.models.WaveformTiny, dp.models.Waveform, dp.models.WaveformXL)}
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(
        [
            "Input sigma",
            "Gap",
            "Method",
            "Waveform RMSE",
            "Timing successes",
            "Timing and height successes",
            "Extra events",
        ]
    )
    for sigma, gap in [(5, i) for i in ("blank", "single", 4, 6, 8, 10, 14)] + [(4, 8), (6, 8)]:
        metrics = {label: [] for label in ("input", *detectors, "waveform", *conditioned)}
        if sigma != 5:
            metrics["calibrated"] = []
        for trial in range(trials):
            offsets = {"blank": [], "single": [0]}.get(gap)
            if offsets is None:
                offsets = [-gap / 2, gap / 2]
            centers = rng.uniform(48, 80) + np.array(offsets)
            heights = rng.uniform(0.45, 1.3, len(centers))
            distance = samples[:, None] - centers
            noisy = np.exp(-0.5 * (distance / sigma) ** 2) @ heights + rng.normal(0, 0.035, samples.size)
            target = np.exp(-0.5 * (distance / (0.3 * sigma)) ** 2) @ heights
            trace = dp.Trace(signal=noisy)
            for label, results in metrics.items():
                if label in detectors:
                    events = trace.detect(detectors[label])
                    positions = events.positions
                    estimates = events.heights
                    output = np.exp(-0.5 * ((samples[:, None] - positions) / (0.3 * sigma)) ** 2) @ estimates
                else:
                    output = (
                        conditioned[label](sigma=sigma).deconvolve(trace).output
                        if label in conditioned
                        else noisy
                        if label == "input"
                        else dp.deconvolve_waveform(
                            trace=trace, amplitude=1.0, sigma=sigma if label == "calibrated" else 5
                        )
                    )
                    positions = find_peaks(output, prominence=0.2, height=0.2)[0]
                    estimates = output[positions]
                expected, observed = _match_peaks(centers, positions, 2)
                exact = len(expected) == len(centers) == len(positions)
                accurate = exact and np.all(abs(estimates[observed] / heights[expected] - 1) <= 0.1)
                results.append((np.mean((output - target) ** 2), exact, accurate, len(positions) - len(expected)))
        for label, results in metrics.items():
            mse, matched, accurate, extra = np.sum(results, axis=0)
            writer.writerow(
                [sigma, gap, label, round(np.sqrt(mse / trials), 4), int(matched), int(accurate), int(extra)]
            )

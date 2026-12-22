"""Export inference layers and select a cutoff using synthetic validation windows."""

import argparse
from pathlib import Path
import json
import numpy as np
from tensorflow import keras
from DeepPeak import Trace
from DeepPeak.benchmarking import _match_peaks
from DeepPeak.detectors import NeuralDeconvolution


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--models", nargs="+", default=["unrolled", "unet", "set"], choices=["unrolled", "unet", "set"])
    args = parser.parse_args()
    for name in args.models:
        model = keras.models.load_model(args.run / f"{name}.keras", compile=False)
        archive = dict(architecture=name, threshold=0.5)
        index = 0
        for layer in model.layers:
            if layer.name == "instrument":
                archive["instrument"] = layer.get_weights()[0]
            elif layer.weights:
                archive[f"w{index}"], archive[f"b{index}"] = layer.get_weights()
                index += 1
        path = args.run / f"inverse-{name}.npz"
        np.savez_compressed(path, **archive)
        detector = NeuralDeconvolution(model=name, path=path)
        probe = np.random.default_rng(8231).uniform(-0.1, 1.3, (32, 64)).astype(np.float32)
        np.testing.assert_allclose(detector.predict_windows(signals=probe), model(probe, training=False).numpy(), atol=2e-4, rtol=2e-4)
        rng = np.random.default_rng(8232)
        validation = []
        for count in [0] * 100 + [1] * 200 + [2] * 500 + [3] * 200:
            center = rng.uniform(40, 88)
            positions = center + (np.arange(count) - (count - 1) / 2) * rng.uniform(3, 18)
            heights = rng.uniform(0.35, 1.35, count)
            sigma = rng.uniform(4.5, 5.5)
            clean = (heights[:, None] * np.exp(-0.5 * ((np.arange(128) - positions[:, None]) / sigma) ** 2)).sum(axis=0)
            signal = clean + rng.normal(0, rng.uniform(0.015, 0.10), 128)
            validation.append((positions, detector.proposals(trace=Trace(signal=signal))))
        scores = []
        for cutoff in np.arange(0.10, 1, 0.025):
            matches = events = proposals = 0
            for truth, rows in validation:
                predicted = rows[rows[:, 1] >= cutoff, 0]
                matches += len(_match_peaks(truth, predicted, 2)[0])
                events += len(truth)
                proposals += len(predicted)
            scores.append((2 * matches / (events + proposals), float(cutoff)))
        best, threshold = max(scores)
        archive["threshold"] = threshold
        np.savez_compressed(path, **archive)
        result = dict(architecture=name, validation_f1=best, threshold=threshold)
        (args.run / f"{name}.json").write_text(json.dumps(result, indent=2) + "\n")
        print(result, flush=True)

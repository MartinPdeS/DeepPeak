"""Select, compress and calibrate compact models with disjoint simulation streams."""

import argparse
from pathlib import Path
import json
import numpy as np
from sklearn.isotonic import IsotonicRegression
from tensorflow import keras
from DeepPeak.benchmarking import _match_peaks, expected_calibration_error, classical_detector, matched_filter, Benchmark, evaluate_detector, make_benchmark_dataset
from DeepPeak.detection.deconvolution import deconvolve_peaks
from DeepPeak.detectors import Compact
from DeepPeak.events import Detector
from train_next import simulate


def assess(*, truth, positions, scores=None, threshold=0.0):
    """Match one-to-one within two samples and retain trace-level counts."""
    counts = []
    outcomes = []
    for i, (centers, proposed) in enumerate(zip(truth, positions, strict=True)):
        predicted = proposed if scores is None else proposed[scores[i] >= threshold]
        actual, found = _match_peaks(centers, predicted, 2)
        flags = np.zeros(len(predicted))
        flags[found] = 1
        outcomes.extend(flags)
        counts.append([len(found), len(predicted), len(centers), np.abs(centers[actual] - predicted[found]).sum()])
    matched, proposals, events, error = np.sum(counts, axis=0)
    return dict(f1=2 * matched / max(1, proposals + events), precision=matched / max(1, proposals), recall=matched / max(1, events), timing_mae=error / max(1, matched)), np.asarray(outcomes), np.array(counts)


def draw(*, seed, count, kernel):
    """Generate an independent split with fractional ground truth in samples."""
    signals, labels = simulate(rng=np.random.default_rng(seed), count=count, kernel=kernel)
    truth = []
    for row in labels:
        centers = np.flatnonzero(row[:, 0])
        truth.append(centers + row[centers, 1])
    return signals[..., 0], truth, labels


def candidates(*, detector, signals):
    """Decode batches with bounded intermediate memory."""
    predictions = []
    for start in range(0, len(signals), 64):
        batch = signals[start : start + 64]
        raw = detector.predict_raw(signals=batch)
        predictions.extend(detector.proposals(signal=signal, raw=output) for signal, output in zip(batch, raw))
    return predictions


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    args = parser.parse_args()
    root = args.run
    manifest = json.loads((root / "training.json").read_text())
    kernel = np.load(root / "kernel.npy") if manifest["profile"] else None
    signals, truth, _ = draw(seed=7402, count=512, kernel=kernel)
    report = {"training": manifest, "validation": {}, "test": {}}
    best = -1
    for filters in manifest["filters"]:
        model = keras.models.load_model(root / f"candidate-{filters}.keras", compile=False)
        packed = {}
        for i, layer in enumerate(layer for layer in model.layers if isinstance(layer, keras.layers.Conv1D)):
            weights, bias = layer.get_weights()
            scale = np.maximum(1e-10, np.max(abs(weights), axis=(0, 1)) / 127)
            packed.update({f"w{i}": np.rint(weights / scale).astype(np.int8), f"s{i}": scale, f"b{i}": bias})
        for mode in ("neural", "fusion"):
            packed[mode + "_threshold"] = 0.0
            packed[mode + "_calibration"] = np.array([[0.0, 1.0], [0.0, 1.0]])
        path = root / f"packed-{filters}.npz"
        np.savez_compressed(path, **packed)
        detector = Compact(path=path)
        full = model(signals[..., None], training=False).numpy()
        float_events = [detector.proposals(signal=x, raw=y) for x, y in zip(signals, full)]
        summary = {"parameters": model.count_params(), "archive_bytes": path.stat().st_size}
        for mode in ("neural", "fusion"):
            detector.sparse = mode == "fusion"
            events = candidates(detector=detector, signals=signals)
            scores = [e.confidence for e in events]
            positions = [e.positions for e in events]
            f1, threshold = max((assess(truth=truth, positions=positions, scores=scores, threshold=t)[0]["f1"], float(t)) for t in np.arange(0.1, 0.91, 0.05))
            packed[mode + "_threshold"] = threshold
            summary[mode] = dict(f1=f1, threshold=threshold)
            if mode == "neural":
                summary["float_f1_at_same_threshold"] = assess(truth=truth, positions=[e.positions for e in float_events], scores=[e.confidence for e in float_events], threshold=threshold)[0]["f1"]
        report["validation"][str(filters)] = summary
        if summary["neural"]["f1"] > best:
            best = summary["neural"]["f1"]
            selected = packed
            report["filters"] = filters
        print(filters, summary, flush=True)
    path = root / "compact.npz"
    np.savez_compressed(path, **selected)
    signals, truth, _ = draw(seed=7403, count=1024, kernel=kernel)
    for mode in ("neural", "fusion"):
        detector = Compact(path=path, sparse=mode == "fusion")
        events = candidates(detector=detector, signals=signals)
        threshold = detector.threshold
        retained = [e[e.confidence >= threshold] for e in events]
        outcomes = assess(truth=truth, positions=[e.positions for e in retained])[1]
        fit = IsotonicRegression(out_of_bounds="clip").fit(np.concatenate([e.confidence for e in retained]), outcomes)
        selected[mode + "_calibration"] = np.stack([fit.X_thresholds_, fit.y_thresholds_])
    np.savez_compressed(path, **selected)
    signals, truth, labels = draw(seed=7404, count=1024, kernel=kernel)
    baselines = {"adaptive": classical_detector(), "matched": matched_filter, "sparse": lambda x: deconvolve_peaks(signal=x - np.median(x))}
    grid = {**baselines}
    for name, method in baselines.items():
        report["test"][name] = assess(truth=truth, positions=[method(x) for x in signals])[0]
    for name in ("general", "overlap", "low-snr", "lite"):
        method = Detector.from_pretrained("deeppeak-" + name)
        grid[name] = method
        positions = [e.positions for start in range(0, len(signals), 64) for e in method.detect_batch(signals=signals[start : start + 64])]
        report["test"][name] = assess(truth=truth, positions=positions)[0]
    bootstrap = np.random.default_rng(7405).integers(0, len(signals), (1000, len(signals)))
    for mode in ("neural", "fusion"):
        detector = Compact(path=path, sparse=mode == "fusion")
        grid[mode] = detector
        events = candidates(detector=detector, signals=signals)
        retained = [e[e.confidence >= detector.threshold] for e in events]
        scores = np.concatenate([e.confidence for e in retained])
        metrics, outcomes, counts = assess(truth=truth, positions=[e.positions for e in retained])
        metrics["raw_ece"] = expected_calibration_error(scores, outcomes)
        metrics["ece"] = expected_calibration_error(np.interp(scores, *detector.calibration), outcomes)
        total = counts[bootstrap].sum(axis=1)
        metrics["f1_interval"] = np.percentile(2 * total[:, 0] / (total[:, 1] + total[:, 2]), [2.5, 97.5]).tolist()
        errors = []
        for centers, row, event in zip(truth, labels, retained):
            actual, found = _match_peaks(centers, event.positions, 2)
            errors.extend(abs(row[row[:, 0] > 0, 2][actual] - event.amplitudes[found]))
        metrics["matched_height_mae"] = float(np.mean(errors))
        report["test"][mode] = metrics
    print(report["test"], flush=True)
    results = Benchmark.resolution(detectors=grid, seed=7406).run()
    report["doublet_mean_f1"] = {name: float(np.mean([row.f1 for row in results if row.method == name])) for name in grid}
    stress = make_benchmark_dataset()
    report["stress_f1"] = {mode: {row.scenario: float(row.f1) for row in evaluate_detector(mode, grid[mode], stress) if row.level == 1} for mode in ("neural", "fusion")}
    (root / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")

"""Paired validation on independently simulated records, with symmetric readout."""

import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import least_squares
from DeepPeak.benchmarking import _match_peaks
from DeepPeak.fpga import Pipeline, V2_RATIO
from DeepPeak.waveforms import _read_peaks
import DeepPeak as dp


def records(*, seed, trials, width, gap):
    """Simulate identical trials for all methods with random sub-sample shifts."""
    rng = np.random.default_rng(seed)
    centers = rng.uniform(55, 73, (trials, 1)) + np.array([-gap / 2, gap / 2])
    heights = rng.uniform(0.45, 1.3, centers.shape)
    if gap <= 0:
        heights[:, 1:] = 0
        if gap < 0:
            heights[:] = 0
    distance = np.arange(128)[None, :, None] - centers[:, None, :]
    signal = (np.exp(-0.5 * (distance / width) ** 2) * heights[:, None, :]).sum(2)
    signal += rng.normal(0, 0.035, signal.shape)
    return signal, centers, heights, distance


def score(*, positions, amplitudes, centers, heights):
    """Require one-to-one matching of every event and no extras."""
    expected, found = _match_peaks(centers, positions, 2)
    timing = len(expected) == len(positions) == len(centers)
    joint = timing and np.all(abs(amplitudes[found] / heights[expected] - 1) <= 0.1)
    return np.array([timing, joint, len(positions) - len(expected), len(centers) - len(expected)], float)


def evaluate(*, models, conditions, seed, trials, teacher=None, references=False):
    """Return one row per model and condition with paired readout success counts."""
    rows = []
    for width, gap in conditions:
        data, centers, heights, distance = records(seed=[seed, width, gap + 1], trials=trials, width=width, gap=gap)
        targets = {
            ratio: (np.exp(-0.5 * (distance / (width * ratio)) ** 2) * heights[:, None, :]).sum(2)
            for ratio in (0.2, 0.24, 0.26, 0.28, 0.3)
        }
        outputs = {}
        if references:
            for ratio, target in targets.items():
                outputs[f"ideal_{ratio}"] = (ratio, target)
        for label, (name, path, ratio) in models.items():
            core = Pipeline(model=name, weights=path, sigma=width)
            # Guard bands prevent neighbouring records from entering the receptive field.
            padded = np.pad(data, ((0, 0), (24, 24)))
            adc = np.floor(padded.ravel() * 4096 + 0.5).astype(int)
            output = core.run(adc=adc)["waveform"][core.latency :].reshape(padded.shape)[:, 24:-24] / 4096
            outputs[label] = (ratio, output)
        if teacher:
            outputs["teacher"] = (0.2, teacher(data, width))
        outcomes = {}
        for label, (ratio, output) in outputs.items():
            totals = np.zeros((2, 4))
            successes = []
            for values, c, h in zip(output, centers, heights):
                for i in range(2):
                    _, pos, amp = _read_peaks(values=values, height=0.2, prominence=0.2, interpolate=bool(i))
                    measures = score(positions=pos, amplitudes=amp, centers=c[h > 0], heights=h[h > 0])
                    totals[i] += measures
                    if i:
                        successes.append(measures[1])
            outcomes[label] = np.array(successes)
            paired = outcomes[label] - outcomes["standard"] if "standard" in outcomes else np.full(trials, np.nan)
            random = np.random.default_rng([8534, width, gap + 1])
            lower, upper = np.quantile(random.choice(paired, (2000, trials)).mean(1), [0.025, 0.975])
            rows.append(
                dict(
                    width=width,
                    gap=gap,
                    model=label,
                    trials=trials,
                    ratio=ratio,
                    sampled=int(totals[0, 1]),
                    gain_low=lower,
                    gain_high=upper,
                    timing=int(totals[1, 0]),
                    joint=int(totals[1, 1]),
                    extra=int(totals[1, 2]),
                    missed=int(totals[1, 3]),
                    rmse=np.sqrt(np.mean((output - targets[ratio]) ** 2)),
                )
            )
        if references and gap > 0:
            sparse = dp.models.Sparse(sigma=width)
            counts = {key: np.zeros(4) for key in ("sparse", "known_count")}
            for signal, c, h in zip(data, centers, heights):
                events = sparse.deconvolve(dp.Trace(signal=signal)).events
                counts["sparse"] += score(positions=events.positions, amplitudes=events.heights, centers=c, heights=h)
                # The fitter knows the count and width, never the gap or centers.
                grid = np.arange(len(signal))
                middle = signal.argmax()

                def residual(parameters):
                    basis = np.exp(-0.5 * ((grid[:, None] - parameters[:2]) / width) ** 2)
                    return basis @ parameters[2:] - signal

                fits = [
                    least_squares(residual, [middle - d, middle + d, 0.7, 0.7], bounds=([0, 0, 0, 0], [127, 127, 4, 4]))
                    for d in (1, 5, 10)
                ]
                fit = min((f for f in fits if f.success), key=lambda f: f.cost)
                counts["known_count"] += score(positions=fit.x[:2], amplitudes=fit.x[2:], centers=c, heights=h)
            for label, (timing, joint, extra, missed) in counts.items():
                rows.append(
                    dict(
                        width=width,
                        gap=gap,
                        model=label,
                        trials=trials,
                        timing=int(timing),
                        joint=int(joint),
                        extra=int(extra),
                        missed=int(missed),
                    )
                )
    return pd.DataFrame(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trials", type=int, default=128)
    parser.add_argument("--teacher", type=Path)
    parser.add_argument("--candidates", type=Path)
    parser.add_argument("--test", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    models = {"standard": ("standard", None, 0.3)}
    if args.candidates:
        for label in ("base-0.2", "base-0.3", "shape-0.2", "full-0.2"):
            models[label] = ("standard", args.candidates / f"{label}.npz", float(label.split("-")[1]))
        for file in sorted(
            [
                *args.candidates.glob("readout-*.npz"),
                *args.candidates.glob("height-*.npz"),
                *args.candidates.glob("calibrated-*.npz"),
            ]
        ):
            models[file.stem] = ("standard", file, float(file.stem.split("-")[1]))
        for name in ("tiny", "standard", "xl"):
            file = args.candidates / f"student-{name}.npz"
            if file.exists():
                models["student-" + name] = (name, file, 0.2)
    if args.test:
        if args.candidates:
            parser.error("Freeze a candidate before testing.")
        models["v2"] = ("v2", None, V2_RATIO)
    teacher = None
    if args.teacher:
        import tensorflow as tf
        from v2_training import teacher_layers, init_network, unfold, integer_network, forward_kernel

        start = init_network(name="standard")
        stages = teacher_layers()
        with np.load(args.teacher) as arrays:
            for i, variable in enumerate(v for stage in stages for v in stage.trainable_variables):
                variable.assign(arrays[f"arr_{i}"])

        def teacher(data, width):
            """Predict in independent windows with learned gradient corrections."""
            signal = tf.constant(data[:, :, None], tf.float32)
            kernel = forward_kernel(width=width, ratio=0.2)
            guess, _ = integer_network(data=signal, width=width, params=start)
            return unfold(signal=signal, width=width, start=guess * 0.75, stages=stages, kernel=kernel)[-1].numpy()[
                :, :, 0
            ]

    conditions = [(5, gap) for gap in (-1, 0, 4, 6, 8, 10, 14)] + [(4, 8), (6, 8)]
    frame = evaluate(
        models=models,
        conditions=conditions,
        seed=835119 if args.test else 274412,
        trials=args.trials,
        teacher=teacher,
        references=args.test,
    )
    frame.to_csv(args.output, index=False, float_format="%.6g")
    print(frame.pivot(index=["width", "gap"], columns="model", values="joint").to_string())

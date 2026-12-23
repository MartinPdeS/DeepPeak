"""Quantization-aware waveform training and paired objective ablations."""

import argparse
from pathlib import Path
import numpy as np
import tensorflow as tf
from v2_training import examples, forward_kernel, init_network, integer_network, teacher_layers, unfold, objective


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=6000)
    parser.add_argument("--seed", type=int, default=56219)
    parser.add_argument("--mode", choices=("base", "shape", "full", "readout", "height"), default="full")
    parser.add_argument("--ratio", type=float, choices=(0.2, 0.24, 0.26, 0.28, 0.3), default=0.2)
    parser.add_argument("--teacher", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--initial", choices=("standard", "tiny", "xl"), default="standard")
    parser.add_argument(
        "--stress", action="store_true", help="Include 1–10 event drift, clipping and correlated noise batches"
    )
    parser.add_argument("--calibrated", action="store_true", help="Focus training on calibrated Gaussian acquisitions")
    args = parser.parse_args()
    if args.teacher and (args.ratio != 0.2 or args.mode != "full"):
        parser.error("Distillation requires the 0.2 multitask target.")
    tf.keras.utils.set_random_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    params = init_network(name=args.initial)
    head = tf.keras.layers.Conv1D(5, 5, padding="same")
    head.build((None, None, params["w5"].shape[1]))
    variables = list(params.values())
    if args.mode in ("full", "readout", "height"):
        variables += head.trainable_variables
    if args.teacher:
        start = init_network(name="standard")
        stages = teacher_layers()
        with np.load(args.teacher) as arrays:
            for i, variable in enumerate(v for stage in stages for v in stage.trainable_variables):
                variable.assign(arrays[f"arr_{i}"])
    optimizer = tf.keras.optimizers.Adam(
        tf.keras.optimizers.schedules.CosineDecay(0.0007, args.steps, alpha=0.025), clipnorm=0.25
    )

    @tf.function
    def train(signal, target, clean, labels, width, distill):
        kernel = forward_kernel(width=width, ratio=args.ratio)
        if distill:
            guess, _ = integer_network(data=signal, width=width, params=start)
            reference = unfold(signal=signal, width=width, start=guess * 0.75, stages=stages, kernel=kernel)
        with tf.GradientTape() as tape:
            prediction, features = integer_network(data=signal, width=width, params=params)
            auxiliary = head(features)
            loss = objective(
                prediction=prediction,
                target=target,
                clean=clean,
                kernel=kernel,
                labels=labels,
                auxiliary=auxiliary,
                mode=args.mode,
            )
            if distill:
                loss += 0.6 * tf.reduce_mean((prediction - reference[-1]) ** 2) + 0.1 * tf.reduce_mean(
                    (prediction - reference[2]) ** 2
                )
        optimizer.apply_gradients(zip(tape.gradient(loss, variables), variables))
        return loss

    for step in range(1, args.steps + 1):
        batch = examples(
            rng=rng,
            count=32,
            ratio=args.ratio,
            stress=args.stress and step % 9 == 0,
            native=True,
            calibrated=args.calibrated,
        )
        loss = train(*batch, bool(args.teacher and step % 4 == 0))
        if step == 1 or step % 500 == 0 or step == args.steps:
            print(step, float(loss), flush=True)
            arrays = {}
            for name, value in params.items():
                if name.startswith("w"):
                    arrays[name] = np.clip(np.floor(value.numpy() * 64 + 0.5), -128, 127).astype(np.int8)
                else:
                    arrays[name] = np.clip(np.floor(value.numpy() * 262144 + 0.5), -2097152, 2097151).astype(np.int32)
            np.savez_compressed(args.output, **arrays)

"""Train a four-stage waveform teacher on fresh simulated records."""

import argparse
import numpy as np
import tensorflow as tf
from v2_training import examples, forward_kernel, init_network, integer_network, teacher_layers, unfold, objective


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=3000)
    parser.add_argument("--batch", type=int, default=12)
    parser.add_argument("--output", required=True)
    parser.add_argument("--response", help="Optional baseline-subtracted isolated response .npy at sigma five")
    args = parser.parse_args()
    response = None
    if args.response:
        response = np.load(args.response)
        if response.ndim != 1 or not np.isfinite(response).all() or response.max() <= 0:
            parser.error("Use a finite isolated response with positive peak.")
        response = response / response.max()
    rng = np.random.default_rng(745101)
    tf.keras.utils.set_random_seed(745101)
    stages = teacher_layers()
    head = tf.keras.layers.Conv1D(5, 9, padding="same")
    head.build((None, None, 5))
    variables = [v for stage in stages for v in stage.trainable_variables] + head.trainable_variables
    print("Teacher parameters", sum(np.prod(v.shape) for v in variables), flush=True)
    start = init_network(name="standard")
    optimizer = tf.keras.optimizers.Adam(
        tf.keras.optimizers.schedules.CosineDecay(0.0007, args.steps, alpha=0.03), clipnorm=0.1
    )

    @tf.function
    def update(signal, target, clean, labels, width):
        kernel = forward_kernel(width=width, ratio=0.2)
        guess, _ = integer_network(data=signal, width=tf.clip_by_value(width, 4.0, 6.0), params=start)
        with tf.GradientTape() as tape:
            predictions = unfold(signal=signal, width=width, start=guess * 0.75, stages=stages, kernel=kernel)
            auxiliary = head(tf.concat([signal, *predictions], axis=2))
            loss = objective(
                prediction=predictions[-1],
                target=target,
                clean=clean,
                kernel=kernel,
                labels=labels,
                auxiliary=auxiliary,
                mode="full",
            )
            loss += 0.12 * sum(tf.reduce_mean((target - p) ** 2) for p in predictions[:-1])
        optimizer.apply_gradients(zip(tape.gradient(loss, variables), variables))
        return loss

    for step in range(1, args.steps + 1):
        loss = update(*examples(rng=rng, count=args.batch, ratio=0.2, stress=step % 7 == 0, template=response))
        if step == 1 or step % 200 == 0 or step == args.steps:
            print(step, float(loss), flush=True)
            np.savez_compressed(args.output, *[v.numpy() for v in variables])

"""Train neural impulse estimators on independent synthetic windows."""

import argparse
from pathlib import Path
import json
import numpy as np
from scipy.ndimage import gaussian_filter1d
import tensorflow as tf
from tensorflow import keras


def simulate(*, rng, count, difficulty, profile=None):
    """Simulate 64 normalized samples with zero to twenty events.

    Spacing and width are expressed on the model grid (five samples per
    nominal sigma). Dense targets carry presence, fractional offset, height,
    width ratio and the clean response of the nominal instrument.
    """
    if count < 1 or not 0 <= difficulty <= 1:
        raise ValueError("Invalid count or curriculum progress.")
    size = rng.choice([0, 1, 2, 3, 4], count, p=[0.08, 0.22, 0.48, 0.16, 0.06])
    crowded = size == 4
    size[crowded] = rng.integers(4, 21, crowded.sum())
    rows, ordinal = np.nonzero(np.arange(20) < size[:, None])
    axis = np.arange(64, dtype=np.float32)
    gaps = rng.uniform(14 - 13 * difficulty, 30, (count, 2))
    close = rng.random(count) < 0.66 * difficulty
    gaps[close] = rng.uniform(1, 12, (close.sum(), 2))
    gaps = np.rint(gaps).astype(int)
    gaps[:, 1] = np.minimum(gaps[:, 1], 50 - gaps[:, 0])
    gaps[size == 1, 0] = 0
    gaps[size <= 2, 1] = 0
    start = rng.integers(5, 59 - gaps.sum(axis=1))
    locations = np.column_stack([start, start + gaps[:, 0], start + gaps.sum(axis=1)])
    centers = locations[rows, np.minimum(ordinal, 2)]
    if crowded.any():
        order = np.argsort(rng.random((crowded.sum(), 54)), axis=1)[:, :20] + 5
        centers[crowded[rows]] = order[np.arange(20) < size[crowded, None]]
    offsets = rng.uniform(-0.45, 0.45, len(rows))
    heights = rng.uniform(0.65, 1.35, count)[rows]
    weak = (ordinal == rng.integers(0, 2, count)[rows]) & (size[rows] > 1)
    heights[weak] *= rng.uniform(0.65 - 0.6 * difficulty, 1, weak.sum())
    family = np.zeros(count, int)
    varied = rng.random(count) < 0.20 * difficulty
    family[varied] = rng.integers(1, 4 if profile is not None else 3, varied.sum())
    ratios = np.ones(len(rows))
    jitter = (rng.random(count) < 0.16 * difficulty)[rows]
    ratios[jitter] = rng.uniform(0.75, 1.25, jitter.sum())
    distance = (axis - (centers + offsets)[:, None]).astype("float32") / 5
    response = np.exp(-0.5 * distance**2)
    nominal = np.zeros((count, 64), np.float32)
    np.add.at(nominal, rows, heights[:, None] * response)
    distance /= ratios[:, None]
    response[jitter] = np.exp(-0.5 * distance[jitter] ** 2)
    lorentz = family[rows] == 1
    response[lorentz] = 1 / (1 + distance[lorentz] ** 2)
    skew = family[rows] == 2
    response[skew] = np.exp(-0.5 * (distance[skew] / np.where(distance[skew] < 0, 0.7, 1.4)) ** 2)
    if profile is not None:
        measured = family[rows] == 3
        response[measured] = np.interp(distance[measured] * 5, np.arange(len(profile)) - len(profile) // 2, profile, left=0, right=0)
    signal = np.zeros_like(nominal)
    np.add.at(signal, rows, heights[:, None] * response)
    snr = rng.uniform(24 * (1 - difficulty), 50, count)
    typical = rng.random(count) < 0.65
    snr[typical] = rng.uniform(20, 40, typical.sum())
    noise = rng.standard_normal(signal.shape, dtype=np.float32)
    colored = rng.random(count) < 0.18 * difficulty
    noise[colored] += gaussian_filter1d(noise[colored], 1.5, axis=1)
    photon = rng.random(count) < 0.10 * difficulty
    signal[photon] = (rng.poisson(np.maximum(0, signal[photon] * 50 + 2)) - 2) / 50
    signal += noise * 10 ** (-snr[:, None] / 20)
    signal += rng.uniform(-0.08, 0.08, (count, 1)) + rng.uniform(-0.12, 0.12, (count, 1)) * (axis / 64 - 0.5)
    signal = np.round(signal, 3)
    target = np.zeros((count, 64, 5), np.float32)
    target[rows, centers, :4] = np.column_stack([np.ones(len(rows)), offsets, heights, ratios])
    target[:, :, 4] = nominal
    return signal, target


def build_network(*, architecture):
    """Build a Gaussian LISTA, U-Net or ordered event-slot predictor."""
    layers = keras.layers
    inputs = keras.Input((64,))
    observed = layers.Reshape((64, 1))(inputs)
    if architecture == "unrolled":
        # The fixed forward operator is a zero-padded, unit-height Gaussian.
        index = np.arange(64)
        kernel = np.exp(-0.5 * ((index[:, None] - index) / 5) ** 2)
        forward = layers.Dense(
            64,
            use_bias=False,
            trainable=False,
            kernel_initializer=keras.initializers.Constant(kernel),
            name="instrument",
        )
        inverse = np.linalg.solve(kernel.T @ kernel + 0.12 * np.eye(64), kernel.T)
        states = [observed]
        impulse = None
        residual = inputs
        for step in range(5):
            update = layers.Dense(
                64,
                kernel_initializer=keras.initializers.Constant(inverse * 0.7),
                bias_initializer=keras.initializers.Constant(-0.008),
                name=f"correction_{step}",
            )(residual)
            impulse = layers.ReLU()(update if impulse is None else layers.Add()([impulse, update]))
            states.append(layers.Reshape((64, 1))(impulse))
            residual = layers.Subtract()([inputs, forward(impulse)])
        states.append(layers.Reshape((64, 1))(residual))
        hidden = layers.Concatenate()(states)
        for width in (9, 7, 5):
            hidden = layers.Conv1D(12, width, padding="same", activation="swish")(hidden)
    elif architecture == "unet":
        skip = layers.Conv1D(12, 9, padding="same", activation="swish")(observed)
        low = layers.Conv1D(16, 7, padding="same", activation="swish")(layers.AveragePooling1D(pool_size=2)(skip))
        bottom = layers.Conv1D(24, 7, padding="same", activation="swish")(layers.AveragePooling1D(pool_size=2)(low))
        up = layers.Concatenate()([low, layers.UpSampling1D()(bottom)])
        features = layers.Conv1D(16, 5, padding="same", activation="swish")(up)
        hidden = layers.Concatenate()([skip, layers.UpSampling1D()(features)])
        hidden = layers.Conv1D(12, 7, padding="same", activation="swish")(hidden)
    elif architecture == "set":
        hidden = inputs
        for units in (128, 128, 96):
            hidden = layers.Dense(units, activation="swish")(hidden)
        outputs = layers.Reshape((20, 4))(layers.Dense(80)(hidden))
        return keras.Model(inputs, outputs, name=architecture)
    else:
        raise ValueError("Unknown architecture.")
    outputs = layers.Conv1D(4, 1, bias_initializer=keras.initializers.Constant([-4.0, 0.0, 0.0, 0.0]))(hidden)
    return keras.Model(inputs, outputs, name=architecture)


def inverse_loss(target, raw):
    """Supervise location, count, amplitude, width, waveform and sparsity."""
    mask, offset, height, width, clean = tf.unstack(target, axis=-1)
    logits, location, amplitude, spread = tf.unstack(raw, axis=-1)
    axis = tf.range(64, dtype=tf.float32)
    probability = tf.sigmoid(logits)
    predicted_height = tf.nn.softplus(amplitude)
    predicted_width = 1 + 0.4 * tf.tanh(spread)
    if raw.shape[1] == 20:
        # Sort the target set by time for a unique assignment of occupied slots.
        indices = tf.math.top_k(mask * (64 - axis), k=20).indices
        mask, offset, height, width = [tf.gather(field, indices, batch_dims=1) for field in (mask, offset, height, width)]
        position = 63 * tf.sigmoid(location)
        error = position - tf.cast(indices, tf.float32) - offset
        profile = tf.exp(-0.5 * ((axis - position[..., None]) / 5) ** 2)
        estimate = tf.reduce_sum((probability * predicted_height)[..., None] * profile, axis=1)
        localization = tf.abs(error) * 0.25
    else:
        shift = 0.5 * tf.tanh(location)
        localization = (shift - offset) ** 2
        # A first-order sub-sample shift of the nominal point response.
        distance = axis[None, :] - axis[:, None]
        response = tf.exp(-0.5 * (distance / 5) ** 2)
        mass = probability * predicted_height
        estimate = mass @ response + (mass * shift) @ (response * distance / 25)
    classification = tf.nn.sigmoid_cross_entropy_with_logits(labels=mask, logits=logits)
    event_loss = localization + (predicted_height - height) ** 2 + 2 * (predicted_width - width) ** 2
    cardinality = tf.reduce_sum(probability - mask, axis=1)
    sparsity = tf.reduce_sum(probability * (1 - probability), axis=1)
    total = tf.reduce_sum(classification, axis=1) + tf.reduce_sum(mask * event_loss, axis=1) + 0.4 * cardinality**2 + 0.03 * sparsity + 10 * tf.reduce_mean((estimate - clean) ** 2, axis=1)
    return tf.reduce_mean(total)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model", choices=["unrolled", "unet", "set"], required=True)
    parser.add_argument("--count", type=int, default=5_000_000)
    parser.add_argument("--profile", type=Path)
    args = parser.parse_args()
    if args.count < 1:
        parser.error("Choose a positive number of training windows.")
    args.output.mkdir(parents=True, exist_ok=True)
    profile = np.load(args.profile, allow_pickle=False) if args.profile else None
    if profile is not None:
        if profile.ndim != 1 or len(profile) < 3 or len(profile) % 2 != 1 or not np.isrealobj(profile) or not np.isfinite(profile).all() or profile[len(profile) // 2] <= 0:
            parser.error("Expected an odd-length, finite real pulse with a positive center.")
        profile = profile / profile[len(profile) // 2]
    keras.utils.set_random_seed(8230)
    rng = np.random.default_rng(8230)
    model = build_network(architecture=args.model)
    model.compile(optimizer=keras.optimizers.Adam(0.001, clipnorm=1.0), loss=inverse_loss)
    for start in range(0, args.count, 512):
        progress = start / args.count
        model.optimizer.learning_rate.assign(0.00012 + 0.0014 * (1 - progress) ** 0.8)
        signals, targets = simulate(rng=rng, count=min(512, args.count - start), difficulty=min(1.0, 0.35 + progress * 2), profile=profile)
        loss = model.train_on_batch(signals, targets)
        if not np.isfinite(loss):
            raise ValueError("Nonfinite loss.")
        if start % 102400 == 0 or start + 512 >= args.count:
            print(args.model, start + len(signals), loss, flush=True)
            model.reset_metrics()
    keras.Model(model.inputs[0], model.outputs[0]).save(args.output / f"{args.model}.keras")
    settings = dict(architecture=args.model, count=args.count, seed=8230, tensorflow=tf.__version__, numpy=np.__version__, profile=args.profile.name if args.profile else None)
    (args.output / f"{args.model}-training.json").write_text(json.dumps(settings, indent=2) + "\n")

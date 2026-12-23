"""Fit offline conditional error and close-pair heads on independent synthetic records."""

import argparse
from pathlib import Path
from DeepPeak.fpga import V2_RATIO
import numpy as np
import tensorflow as tf
from DeepPeak.fpga import Pipeline
from DeepPeak.waveforms import _features


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--v2", action="store_true", help="Train against the V2 archive and target only")
    args = parser.parse_args()
    ratio = V2_RATIO if args.v2 else 0.3
    archive = ("v2-" if args.v2 else "") + "diagnostics.npz"
    tf.keras.utils.set_random_seed(86524)
    rng = np.random.default_rng(86524)
    samples = np.arange(112)
    inputs, labels = [], []
    for model in ("v2",) if args.v2 else ("tiny", "standard", "xl"):
        for sigma in np.linspace(4, 6, 9):
            core = Pipeline(model=model, sigma=sigma)
            count = 768
            centers = rng.uniform(45, 54, (count, 1))
            gap = rng.uniform(2, 18, (count, 1))
            centers = np.hstack([centers, centers + gap])
            number = rng.choice(3, (count, 1), p=[0.06, 0.34, 0.60])
            heights = rng.uniform(0.3, 1.35, (count, 2)) * (np.arange(2) < number)
            distance = samples[None, :, None] - centers[:, None, :]
            signals = (np.exp(-0.5 * (distance / sigma) ** 2) * heights[:, None, :]).sum(2)
            signals += rng.normal(size=signals.shape) * rng.uniform(0.003, 0.065, (count, 1))
            target = (np.exp(-0.5 * (distance / (ratio * sigma)) ** 2) * heights[:, None, :]).sum(2)
            adc = np.floor(signals.ravel() * 4096 + 0.5).astype(int)
            prediction = core.run(adc=adc)["waveform"][core.latency :].reshape(signals.shape) / 4096
            feature = _features(signal=signals.ravel(), output=prediction.ravel(), sigma=sigma, model=model)
            close = (np.abs(distance).min(2) < sigma) & (number == 2) & (gap < 1.3 * sigma)
            error = abs(target - prediction)
            # Ignore all samples that can see another record through the CNN or head.
            inputs.append(feature.reshape(count, len(samples), -1)[:, 32:80:2].reshape(-1, feature.shape[1]))
            labels.append(np.stack([error, close], -1)[:, 32:80:2].reshape(-1, 2))
    features = np.vstack(inputs).astype("float32")
    outcomes = np.vstack(labels).astype("float32")
    head = tf.keras.Sequential(
        [
            tf.keras.Input((features.shape[1],)),
            tf.keras.layers.Dense(32, activation="relu"),
            tf.keras.layers.Dense(16, activation="relu"),
            tf.keras.layers.Dense(2),
        ]
    )

    def objective(truth, output):
        """Estimate the conditional 90th absolute error percentile and close-pair score."""
        delta = truth[:, 0] - tf.nn.softplus(output[:, 0])
        return 12 * tf.maximum(0.9 * delta, -0.1 * delta) + tf.nn.sigmoid_cross_entropy_with_logits(
            labels=truth[:, 1], logits=output[:, 1]
        )

    head.compile(optimizer=tf.keras.optimizers.Adam(0.003), loss=objective)
    head.fit(features, outcomes, batch_size=512, epochs=18, verbose=2)
    np.savez_compressed(Path(__file__).resolve().parents[1] / "DeepPeak/weights" / archive, *head.get_weights())

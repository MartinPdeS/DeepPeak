"""Fully convolutional Gaussian pulse localization and reconstruction."""

from dataclasses import dataclass
from pathlib import Path
from time import perf_counter
import json
from scipy.ndimage import gaussian_filter1d
import numpy as np
import tensorflow as tf
from tensorflow import keras


def DeepPeakNet(*, filters: int = 24, dilation_layers: int = 7) -> keras.Model:
    """Build a variable-length residual detector.

    Parameters
    ----------
    filters : int
        Channels per residual block.
    dilation_layers : int
        Number of residual blocks using a symmetric dilation schedule.

    Returns
    -------
    keras.Model
        Maps (batch, samples, 1) to six raw channels. Decode with
        :func:`decode` before interpreting physical parameters.
    """
    inputs = keras.Input((None, 1))
    hidden = keras.layers.Conv1D(filters, 7, padding="same")(inputs)
    if not 1 <= dilation_layers <= 16:
        raise ValueError("Choose 1 to 16 dilation layers.")
    for index in range(dilation_layers):
        dilation = 2 ** min(index, dilation_layers - index - 1)
        block = keras.layers.Conv1D(filters, 5, padding="same", dilation_rate=dilation, activation="swish")(hidden)
        hidden = keras.layers.Add()([hidden, keras.layers.Conv1D(filters, 1)(block)])
    outputs = keras.layers.Conv1D(6, 1, bias_initializer=keras.initializers.Constant([-4.0, 0.0, 0.0, 0.0, 0.0, -2.0]))(hidden)
    return keras.Model(inputs, outputs, name="DeepPeakNet")


def decode(*, raw):
    """Return score, offset (samples), height, sigma (samples), baseline and height scale."""
    score, offset, height, width, baseline, scale = tf.unstack(raw, axis=-1)
    return (
        tf.sigmoid(score),
        0.5 * tf.tanh(offset),
        tf.nn.softplus(height),
        1.0 + 8.0 * tf.sigmoid(width),
        baseline,
        0.01 + tf.nn.softplus(scale),
    )


def reconstruction_loss(target, raw):
    """Combine location, masked Gaussian parameter, baseline and waveform losses.

    Parameters
    ----------
    target : tensor
        Shape (batch, samples, 6), containing event mask, fractional offset,
        height, sigma, baseline and clean signal including baseline.
    raw : tensor
        Network output of the same shape.
    """
    mask, shift, amplitude, sigma, background, clean = tf.unstack(target, axis=-1)
    score, offset, height, width, baseline, scale = decode(raw=raw)
    location = tf.nn.weighted_cross_entropy_with_logits(labels=mask, logits=raw[..., 0], pos_weight=12.0)
    residual = height - amplitude
    parameters = (offset - shift) ** 2 + (width - sigma) ** 2 / 16 + residual**2
    parameters += 0.05 * (tf.math.log(scale) + 0.5 * (residual / scale) ** 2)
    # Condition reconstruction on labelled centers while training. This keeps
    # gradients for pulse shape independent of classification imbalance.
    distance = tf.range(-24.0, 25.0) - offset[..., None]
    pulses = (height * mask)[..., None] * tf.exp(-0.5 * (distance / width[..., None]) ** 2)
    waveform = baseline + tf.signal.overlap_and_add(pulses, 1)[:, 24:-24]
    return tf.reduce_mean(location + (baseline - background) ** 2 + (waveform - clean) ** 2) + tf.reduce_sum(mask * parameters) / tf.maximum(1.0, tf.reduce_sum(mask))


@dataclass
class TrainingResult:
    """Best validation model, per-epoch losses and elapsed training seconds."""

    model: keras.Model
    history: dict
    best_epoch: int
    training_duration: float

    @property
    def plot(self):
        """Access learning and prediction figures."""
        from .views import TrainingPlots

        return TrainingPlots(self)

    def save(self, path):
        """Save the best model and history in a new directory."""
        path = Path(path)
        path.mkdir(parents=True, exist_ok=False)
        self.model.save(path / "model.keras")
        (path / "training.json").write_text(json.dumps(dict(history=self.history, best_epoch=self.best_epoch, training_duration=self.training_duration)))

    @classmethod
    def load(cls, path):
        """Restore a saved model for inference without optimizer state."""
        path = Path(path)
        return cls(
            keras.models.load_model(path / "model.keras", compile=False),
            **json.loads((path / "training.json").read_text()),
        )


class Trainer:
    """Train or fine-tune a DeepPeakNet model on labelled Gaussian traces."""

    def __init__(self, *, model=None, seed: int = 73, filters: int = 24, learning_rate: float = 0.002, batch_size: int = 32):
        """Initialize weights and the training sampler with a fixed seed."""
        keras.utils.set_random_seed(seed)
        self.rng = np.random.default_rng(seed)
        self.model = model if model is not None else DeepPeakNet(filters=filters)
        if learning_rate <= 0 or batch_size < 1:
            raise ValueError("Positive learning rate and batch size required.")
        self.learning_rate = learning_rate
        self.batch_size = batch_size
        self._compiled = False

    def simulate(self, *, count: int, length: int = 128, spacing: int = 9, noise: float = 0.16):
        """Return float32 signals and six-channel labels with two jittered pairs per trace."""
        if length < 96 or not 2 <= spacing <= 20 or count < 1 or noise < 0.01:
            raise ValueError("Invalid training dimensions, spacing or noise.")
        samples = np.arange(length)
        starts = self.rng.integers(10, length // 2 - 24, (count, 2)) + [0, length // 2]
        centers = np.sort(np.concatenate([starts, starts + self.rng.integers(spacing, 25, starts.shape)], axis=1))
        offsets = self.rng.uniform(-0.5, 0.5, centers.shape)
        widths = self.rng.uniform(2.5, 7.0, centers.shape)
        heights = self.rng.uniform(0.35, 1.45, centers.shape)
        heights[self.rng.random(centers.shape) < 0.25] = 0
        baseline = self.rng.uniform(-0.2, 0.2, (count, 1)) + self.rng.uniform(-0.2, 0.2, (count, 1)) * samples / length
        distance = samples - (centers + offsets)[..., None]
        clean = baseline + (heights[..., None] * np.exp(-0.5 * (distance / widths[..., None]) ** 2)).sum(axis=1)
        observed = clean + self.rng.normal(size=clean.shape) * self.rng.uniform(0.01, noise, (count, 1))
        labels = np.zeros((count, length, 6), np.float32)
        labels[np.arange(count)[:, None], centers, :4] = np.stack([heights > 0, offsets, heights, widths], axis=-1)
        labels[..., 4] = baseline
        labels[..., 5] = clean
        return observed[..., None].astype("float32"), labels

    def _targets(self, dataset):
        """Validate architecture-specific target shape and physical support."""
        if dataset.labels is None:
            raise ValueError("Labelled training traces required.")
        if self.model.output_shape[-1] == 1:
            return gaussian_filter1d(dataset.labels.astype("float32"), 1.0, axis=1)[..., None] * np.sqrt(2 * np.pi)
        if dataset.events is None or dataset.clean_signals is None:
            raise ValueError("DeepPeakNet requires individual event parameters and clean signals.")
        if np.any(dataset.labels > 1):
            raise ValueError("DeepPeakNet can encode only one event per sample.")
        labels = np.zeros((*dataset.signals.shape, 6), dtype="float32")
        labels[..., 5] = dataset.clean_signals
        for row, events in enumerate(dataset.events):
            if np.any((events.widths < 1) | (events.widths > 9)):
                raise ValueError("Resample to Gaussian sigma between one and nine samples for DeepPeakNet.")
            labels[row, events.indices, :4] = np.column_stack([np.ones(len(events)), events.positions - events.indices, events.heights, events.widths])
            labels[row, :, 4] = events.baseline
        return labels

    def fit(
        self,
        *,
        training=None,
        validation=None,
        signals=None,
        labels=None,
        epochs: int = 10,
        batch_size: int | None = None,
        early_stopping: int | None = None,
    ):
        """Fit a Dataset and return TrainingResult, or fit explicit arrays and return the model.

        Validation must use independent acquisition IDs. Early stopping restores
        the weights with lowest validation loss. Epochs are one-based.
        """
        batch_size = self.batch_size if batch_size is None else batch_size
        if training is not None:
            if signals is not None or labels is not None:
                raise ValueError("Choose a training dataset or explicit arrays.")
            signals = training.signals[..., None]
        if signals is None or signals.ndim != 3 or signals.shape[-1] != 1 or min(len(signals), epochs, batch_size) < 1:
            raise ValueError("Expected (batch, samples, 1) inputs and positive batch counts.")
        if validation is not None and (training is None or set(training.acquisition) & set(validation.acquisition)):
            raise ValueError("Training and validation require disjoint acquisition IDs.")
        if early_stopping is not None and (early_stopping < 1 or validation is None):
            raise ValueError("Early stopping requires validation and positive patience.")
        if not isinstance(self.model, keras.Model):
            if self.model.sequence_length is None:
                self.model.sequence_length = signals.shape[1]
            self.model = self.model.build()
        channels = self.model.output_shape[-1]
        if self.model.input_shape[1] not in (None, signals.shape[1]) or channels not in (1, 6):
            raise ValueError("Incompatible model input length or output channels.")
        if training is not None:
            labels = self._targets(training)
        if labels is None or labels.shape != signals.shape[:2] + (channels,) or not np.isfinite(signals).all() or not np.isfinite(labels).all():
            raise ValueError("Expected finite inputs with aligned model targets.")
        if validation is not None:
            if validation.signals.shape[1] != signals.shape[1] or not np.isfinite(validation.signals).all():
                raise ValueError("Expected finite, equal-length validation traces.")
            truth = self._targets(validation)
        if not self._compiled:
            self.model.compile(
                optimizer=keras.optimizers.Adam(self.learning_rate, clipnorm=1.0),
                loss=reconstruction_loss if channels == 6 else "huber",
            )
            self._compiled = True
        started = perf_counter()
        history = {"loss": [], "val_loss": []}
        best = np.inf
        best_epoch = 0
        for epoch in range(1, epochs + 1):
            order = self.rng.permutation(len(signals))
            self.model.reset_metrics()
            for start in range(0, len(order), batch_size):
                indices = order[start : start + batch_size]
                loss = self.model.train_on_batch(signals[indices], labels[indices], return_dict=True)["loss"]
            history["loss"].append(float(loss))
            if validation is not None:
                self.model.reset_metrics()
                for start in range(0, len(validation), batch_size):
                    loss = self.model.test_on_batch(
                        validation.signals[start : start + batch_size, :, None],
                        truth[start : start + batch_size],
                        return_dict=True,
                    )["loss"]
                history["val_loss"].append(float(loss))
            if not np.isfinite(loss):
                raise ValueError("Nonfinite training or validation loss.")
            if validation is None or loss < best:
                best = float(loss)
                best_epoch = epoch
                if validation is not None:
                    best_weights = self.model.get_weights()
            elif early_stopping is not None and epoch - best_epoch >= early_stopping:
                break
        if validation is not None:
            self.model.set_weights(best_weights)
        if training is None:
            return self.model
        return TrainingResult(self.model, history, best_epoch, perf_counter() - started)

    def evaluate(self, dataset):
        """Return loss on held-out labelled data."""
        targets = self._targets(dataset)
        return float(self.model.evaluate(dataset.signals[..., None], targets, batch_size=self.batch_size, verbose=0, return_dict=True)["loss"])

    def export_onnx(self, *, path: Path):
        """Export raw channels with optional tf2onnx installed."""
        import tf2onnx

        signature = [tf.TensorSpec([None, None, 1], tf.float32, name="signal")]

        @tf.function(input_signature=signature)
        def inference(signal):
            """Compute raw network outputs."""
            return self.model(signal, training=False)

        tf2onnx.convert.from_function(inference, input_signature=signature, output_path=str(path))

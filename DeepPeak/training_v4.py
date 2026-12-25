"""Offline quantization-aware training. Imported only on explicit training requests."""

from io import BytesIO
import numpy as np
import tensorflow as tf
from .fpga import Pipeline


def _quantize(*, value, scale, limit):
    """Match the RTL rounding rule with straight-through gradients."""
    bounded = tf.clip_by_value(value, -limit / scale, (limit - 1) / scale)
    return bounded + tf.stop_gradient(tf.floor(bounded * scale + 0.5) / scale - bounded)


def fit(*, profile, steps, seed, sigma, dataset=None, scientific_teacher=False):
    """Distill a fixed-latency student with adaptive replay of high-loss windows."""
    if type(steps) is not int or steps < 1 or profile not in ("nano", "standard", "precision"):
        raise ValueError("Choose a V4 profile and a positive step count.")
    if scientific_teacher:
        from .scientific import Scientific
        from .core.types import Trace

        if dataset is None:
            raise ValueError("Scientific distillation requires calibrated windows.")
    rng = np.random.default_rng(seed)
    tf.keras.utils.set_random_seed(seed)
    initial = Pipeline(model="v3-" + profile, sigma=sigma)
    teacher = Pipeline(model="v3-precision", sigma=sigma)
    teacher_layers = [(tf.constant(layer.weights / 64, tf.float32), tf.constant(layer.bias / 262144, tf.float32), layer.spacing) for layer in teacher.layers]
    dilations = [layer.spacing for layer in initial.layers]
    last = len(dilations) - 1
    variables = {}
    masks = []
    skips = []
    with np.load(initial.weights_path) as archive:
        for i in range(last + 1):
            for key in "wbsngh":
                value = archive[f"{key}{i}"]
                if i == last:
                    if key == "w":
                        value = np.concatenate((value, value[:, :, :1] * 0.03), axis=2)
                    else:
                        value = np.r_[value, 1.0 if key == "b" else 0.0]
                variables[f"{key}{i}"] = tf.Variable(value, dtype=tf.float32)
            kernel = variables[f"w{i}"]
            live = tf.cast(kernel != 0, tf.float32)
            masks.append(tf.Variable(live, trainable=False))
            skip = np.zeros(kernel.shape, np.float32)
            if 0 < i < last:
                skip[len(skip) // 2] = np.eye(kernel.shape[1])
            skips.append(tf.constant(skip))
            kernel.assign_sub(skip)
    optimizer = tf.keras.optimizers.Adam(tf.keras.optimizers.schedules.CosineDecay(0.0015 if profile == "nano" else 0.00075, steps, alpha=0.025), clipnorm=0.25)

    @tf.function
    def update(*, signal, target, offset, noise, blur):
        """Learn residual kernels and fold each identity path before quantization."""
        teacher_signal = signal
        for weight, bias, dilation in teacher_layers:
            teacher_signal = tf.nn.relu(tf.nn.convolution(teacher_signal, weight, padding="SAME", dilations=[dilation]) + bias)
        if scientific_teacher:
            teacher_signal = tf.concat([target[:, :, 7:8], teacher_signal[:, :, 1:]], axis=2)
        with tf.GradientTape() as tape:
            x = signal
            for i, dilation in enumerate(dilations):
                gain = 1 + variables[f"g{i}"] * offset + variables[f"h{i}"] * noise
                weight = _quantize(value=(variables[f"w{i}"] + skips[i]) * masks[i] * gain, scale=64, limit=128)
                bias = variables[f"b{i}"] + variables[f"s{i}"] * offset + variables[f"n{i}"] * noise
                x = tf.nn.convolution(x, weight, padding="SAME", dilations=[dilation]) + _quantize(value=bias, scale=262144, limit=2097152)
                x = _quantize(value=tf.nn.relu(x), scale=4096, limit=32768)
            residual = x[:, :, :3] - target[:, :, :3]
            height, mask, width, clean = tf.unstack(target[:, :, 3:7], axis=-1)
            relative = (x[:, :, 3] - height) / (0.12 + height)
            difference = tf.stop_gradient(abs(residual[:, :, 0])) - x[:, :, 4]
            forward = tf.nn.conv1d(x[:, :, :1], blur, 1, "SAME")[:, :, 0]
            soft = (x[:, :, :3] - teacher_signal[:, :, :3]) ** 2
            shape = tf.reduce_sum(tf.math.log1p(20 * residual**2) * [1.0, 0.35, 0.35] + 0.25 * soft, axis=-1)
            weak = mask * tf.where(height < 0.4, 1.8, 1.0)
            losses = tf.reduce_mean(shape + weak * (tf.math.log1p(65 * relative**2) + 1.4 * (x[:, :, 5] - width) ** 2) + 0.9 * tf.maximum(0.9 * difference, -0.1 * difference) + 0.45 * (forward - clean) ** 2, axis=1)
            loss = tf.reduce_mean(losses)
        optimizer.apply_gradients(zip(tape.gradient(loss, list(variables.values())), variables.values()))
        return losses

    budget = {"nano": 64, "standard": 256, "precision": 768}[profile]
    if dataset is not None:
        calibration = dataset.metadata["calibration"]
        amplitude = np.percentile(calibration.heights, 90)
        baseline = np.median(calibration.background)
        rms = calibration.noise_rms / amplitude
        if dataset.events is None or dataset.clean_signals is None or not np.isclose(dataset.sampling_rate, calibration.sampling_rate) or not 0 <= rms <= 0.07:
            raise ValueError("Provide labelled windows with compatible calibration and RMS.")
        slots = max(1, max(map(len, dataset.events)))
        length = dataset.signals.shape[1]
    else:
        length = 96
        slots = 3
    if scientific_teacher:
        offline = Scientific(response="gaussian", sigma=sigma, noise_std=rms)
        teacher_output = np.stack([offline.deconvolve(Trace(signal=(row - baseline) / amplitude)).output for row in dataset.signals])
    replay = None
    for step in range(steps):
        if step % 100 == 0 or step == steps - 1:
            fraction = min(1, (step + 1) / (0.45 * steps))
            scores = []
            for i in range(last + 1):
                kernel = abs((variables[f"w{i}"] + skips[i]).numpy())
                rank = kernel / np.maximum(kernel.max((0, 1)), 1e-8)
                scores.append(rank.ravel())
            scores = np.concatenate(scores)
            keep = round(budget + (np.count_nonzero(scores) - budget) * (1 - fraction))
            active = np.zeros_like(scores)
            active[np.argsort(scores)[-keep:]] = 1
            for mask in masks:
                size = np.prod(mask.shape)
                mask.assign(active[:size].reshape(mask.shape))
                active = active[size:]
        count = 32
        if dataset is None:
            declared = rng.uniform(*((3, 4) if sigma < 4 else (6, 12) if sigma > 6 else (4, 6)))
            if rng.random() < 0.25:
                declared = sigma
            rms = rng.uniform(0.008, 0.065) if rng.random() < 0.4 else 0.035
            actual = declared * (1 + rng.uniform(-0.14, 0.14) if rng.random() < 0.38 else 1 + rng.normal(0, 0.01))
            widths = np.full((count, slots), actual)
            number = rng.choice(4, count, p=[0.05, 0.2, 0.67, 0.08])
            centers = np.cumsum(rng.uniform(0.6, 2.7, (count, slots)) * actual, axis=1)
            centers += rng.uniform(43, 53, (count, 1)) - (centers[:, :1] + centers[:, 1:2]) / 2
            heights = rng.uniform(0.38, 1.35, centers.shape)
            heights[:9, 1] = heights[:9, 0] * rng.uniform(0.14, 0.46, 9)
            heights[9:15, 0] = heights[9:15, 1] * rng.uniform(0.14, 0.46, 6)
            heights *= np.arange(slots) < number[:, None]
        else:
            declared = sigma
            rows = rng.integers(len(dataset), size=count)
            centers = np.zeros((count, slots))
            heights = np.zeros_like(centers)
            widths = np.full_like(centers, sigma)
            for i, row in enumerate(rows):
                truth = dataset.events[row]
                centers[i, : len(truth)] = truth.positions
                heights[i, : len(truth)] = truth.heights / amplitude
                widths[i, : len(truth)] = truth.widths
        distance = np.arange(length)[None, :, None] - centers[:, None, :]
        if dataset is None:
            clean = (heights[:, None] * np.exp(-0.5 * (distance / widths[:, None]) ** 2)).sum(2)
            signal = clean + rng.normal(0, rms, clean.shape)
        else:
            signal = (dataset.signals[rows] - baseline) / amplitude
            clean = dataset.clean_signals[rows] / amplitude
        target = [(heights[:, None] * np.exp(-0.5 * (distance / (widths[:, None] * ratio)) ** 2)).sum(2) for ratio in (0.26, 0.18, 0.35)]
        nearest = np.where(heights[:, None] > 0, abs(distance), np.inf)
        index = nearest.argmin(2)
        target.extend([np.take_along_axis(heights, index, axis=1), nearest.min(2) < 0.95, np.take_along_axis(widths, index, axis=1) / declared, clean])
        if scientific_teacher:
            target.append(teacher_output[rows])
        target = np.stack(target, axis=2)
        if replay is not None and dataset is not None:
            signal[:5], target[:5] = replay
        blur = np.exp(-0.5 * (np.arange(-24, 25) / (declared * np.sqrt(1 - 0.26**2))) ** 2)
        losses = update(
            signal=tf.constant(np.clip(np.floor(signal[..., None] * 4096 + 0.5), -32768, 32767) / 4096, tf.float32),
            target=tf.constant(target, tf.float32),
            offset=tf.constant(declared / (2 if sigma > 6 else 1) - 5, tf.float32),
            noise=tf.constant(rms / 0.035 - 1, tf.float32),
            blur=tf.constant(blur[:, None, None] / (0.26 * blur.sum()), tf.float32),
        )
        if dataset is not None:
            hard = np.argsort(losses.numpy()[5:])[-5:] + 5
            replay = signal[hard], target[hard]
    result = {key: value.numpy() for key, value in variables.items()}
    for i, mask in enumerate(masks):
        result[f"w{i}"] = (variables[f"w{i}"] + skips[i]).numpy() * mask.numpy()
    archive = BytesIO()
    np.savez(archive, **result)
    return archive.getvalue()

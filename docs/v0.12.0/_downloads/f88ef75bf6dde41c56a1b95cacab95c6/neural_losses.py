"""
Neural losses and configurable training
=======================================

Use serializable losses with any DeepPeak deconvolution architecture.
"""

# sphinx_gallery_thumbnail_path = '_static/training/neural_losses.png'

# %%
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf

from DeepPeak.models import (
    ShapeAwarePulseLoss,
    SmoothBinaryCrossentropy,
    TrainingConfig,
    WeightedBinaryCrossentropy,
    WeightedHuber,
)

# %%
# The reconstruction losses accept targets and predictions with either
# ``(batch, length)`` or ``(batch, length, 1)`` shapes.
samples = np.arange(128)
pulse = np.exp(-0.5 * ((samples - 64) / 5) ** 2)
y_true = tf.constant(pulse[None, :, None], dtype=tf.float32)
y_pred = tf.roll(y_true, shift=3, axis=1)

losses = {
    "weighted huber": WeightedHuber(delta=0.25, alpha=2.0),
    "shape aware pulse": ShapeAwarePulseLoss(
        amplitude_weight=1.0,
        shape_weight=0.25,
        smoothness_weight=0.05,
    ),
    "weighted BCE": WeightedBinaryCrossentropy(alpha=2.0),
    "smooth BCE": SmoothBinaryCrossentropy(alpha=2.0, smoothness_weight=0.02),
}

values = {name: float(loss(y_true, y_pred).numpy()) for name, loss in losses.items()}
print(values)

# %%
# Shift the predicted pulse
# -------------------------
# Compare each loss with its own value for a perfectly aligned pulse.
# The penalties use different scales, so the vertical ordering does
# not rank the objectives by quality.
shifts = np.arange(-8, 9)
figure, axis = plt.subplots(figsize=(7, 3.6), layout="constrained")
for name, loss in losses.items():
    aligned = float(loss(y_true, y_true))
    penalties = [
        float(loss(y_true, tf.roll(y_true, shift=int(shift), axis=1))) - aligned
        for shift in shifts
    ]
    axis.plot(shifts, penalties, marker=".", label=name)
axis.set(xlabel="Prediction shift (samples)", ylabel="Loss relative to alignment")
axis.legend()
plt.show()

# %%
# .. only:: training_previews
#
#    .. figure:: /_static/training/neural_losses.png
#       :alt: Penalty for shifting the predicted pulse away from the target. The two cross-entropy curves overlap.
#
#       Penalty for shifting the predicted pulse away from the target. The two cross-entropy curves overlap.

# %%
# Pass the same configuration to DenseNet, WaveNet, or UNet1D.
#
# .. code-block:: python
#
#     model.fit(signals, clean_signals, config=TrainingConfig(
#         epochs=50, validation_split=0.2, patience=6,
#     ))
config = TrainingConfig(epochs=20, validation_split=0.2, patience=5)
print(config)

"""
Train WaveNet to recover a clean waveform
=========================================

Can a small network suppress noise while preserving pulse height? Train a
WaveNet from scratch, then compare its reconstruction with both the measured
input and the known clean waveform. Install the optional dependencies with
``pip install "DeepPeak[ml]"`` to run this example on a CPU.
"""

# sphinx_gallery_thumbnail_path = '_static/training/train_waveform_denoiser.png'

# %%
# Generate independent training and test acquisitions
# ---------------------------------------------------
# Each trace contains up to three Gaussian pulses. The samples and the clean
# target share the same voltage scale. Keeping the original scale lets the
# network learn absolute pulse heights.
import matplotlib.pyplot as plt
import numpy as np
from DeepPeak import Gaussian, SignalGenerator, UniformCount
from DeepPeak.models import TrainingConfig, WaveNet

generator = SignalGenerator(sequence_length=128)
settings = dict(
    kernel=Gaussian(amplitude=(0.5, 1.5), position=(16, 112), width=(3, 6)),
    peak_count=UniformCount(bounds=(1, 3)),
    noise_std=0.15,
)
training = generator.generate(n_samples=384, seed=10, **settings)
test = generator.generate(n_samples=64, seed=11, **settings)

# %%
# Fit noisy inputs to clean targets
# ---------------------------------
# The linear output predicts voltage at each sample. DeepPeak prepares arrays
# of shape (traces, samples, 1). Keras reserves 20% of the training traces for
# validation, and early stopping monitors their loss.
model = WaveNet(sequence_length=128, num_filters=12, num_dilation_layers=3,
                output_activation="linear", loss="huber", metrics=("mae",), seed=12)
history = model.fit_dataset(
    training, target="clean_signals", normalization="none",
    config=TrainingConfig(epochs=14, batch_size=32, validation_split=0.2,
                          patience=4, seed=12, verbose=0),
)

# %%
# Compare with leaving the noisy signal unchanged
# -----------------------------------------------
# Compute both errors over the same held-out traces. The voltage error
# summarizes the entire waveform; the overlay lets you inspect whether the
# network attenuates a narrow peak even when the average error is small.
result = model.evaluate_dataset(test, target="clean_signals", normalization="none")
input_mae = np.mean(np.abs(result.inputs - result.targets))
print(f"Noisy input MAE: {input_mae:.3f} V")
print(f"WaveNet MAE: {result['mae']:.3f} V")

# %%
figure, (loss_axis, trace_axis) = plt.subplots(1, 2, figsize=(10, 3.6), layout="constrained")
epochs = np.arange(1, len(history.history["loss"]) + 1)
loss_axis.plot(epochs, history.history["loss"], label="Training")
loss_axis.plot(epochs, history.history["val_loss"], label="Validation")
loss_axis.set(xlabel="Epoch", ylabel="Huber loss")
loss_axis.legend()
trace_axis.plot(result.inputs[0, :, 0], color="0.7", label="Noisy input")
trace_axis.plot(result.targets[0, :, 0], color="black", label="Clean target")
trace_axis.plot(result.predictions[0, :, 0], "--", label="WaveNet")
trace_axis.set(xlabel="Sample index", ylabel="Signal (V)")
trace_axis.legend()
plt.show()

# %%
# .. only:: training_previews
#
#    .. figure:: /_static/training/train_waveform_denoiser.png
#       :alt: Training and validation loss beside a held-out noisy waveform, its clean target, and the WaveNet prediction.
#
#       In the seeded CPU run, mean absolute error across 64 held-out synthetic traces
#       fell from 0.120 V for the noisy input to 0.027 V for the reconstruction.

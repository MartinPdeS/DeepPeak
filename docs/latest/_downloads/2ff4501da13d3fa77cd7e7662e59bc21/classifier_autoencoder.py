"""
U-Net Deconvolver: Reconstructing Clean Pulse Traces
====================================================================

This example demonstrates how to train DeepPeak's U-Net as a deconvolver.

We will:
- Generate a dataset of noisy signals with random Lorentzian peaks
- Build and train a U-Net reconstruction model
- Visualize the training process and reconstructed signals

.. note::
    This example is fully reproducible and suitable for Sphinx-Gallery documentation.

"""

# sphinx_gallery_thumbnail_path = '_static/training/classifier_autoencoder.png'

# %%
# Imports and reproducibility
# -----------------------------
import tensorflow as tf
from DeepPeak.models import TrainingConfig, UNet1D
from DeepPeak.generation import SignalGenerator
from DeepPeak import Lorentzian, UniformCount

tf.keras.utils.set_random_seed(42)

# %%
# Generate synthetic dataset
# ---------------------------
NUM_PEAKS = 3
SEQUENCE_LENGTH = 200

pulse_kernel = Lorentzian(
    amplitude=(1, 20),
    position=(0.1 * SEQUENCE_LENGTH, 0.9 * SEQUENCE_LENGTH),
    width=(3, 5),
)

generator = SignalGenerator(sequence_length=SEQUENCE_LENGTH)

dataset = generator.generate(
    n_samples=100,
    kernel=pulse_kernel,
    peak_count=UniformCount(bounds=(NUM_PEAKS, NUM_PEAKS)),
    noise_std=0.1,
    categorical_peak_count=False,
    seed=42,
)

# %%
# Visualize observed and clean example signals
# -------------------------------------------------------------
dataset.plot(number_of_samples=3, reference_pulse_trace=dataset.clean_signals)

# %%
# .. only:: training_previews
#
#    .. figure:: /_static/training/classifier_autoencoder_inputs.png
#       :alt: Observed synthetic signals and the clean targets.
#
#       Observed synthetic signals and the clean targets.

# %%
# Build and summarize the U-Net deconvolver
# ------------------------------------------
unet = UNet1D(
    sequence_length=SEQUENCE_LENGTH,
    num_filters=32,
    num_levels=3,
    kernel_size=3,
    optimizer="adam",
    loss="huber",
    metrics=["mae"],
)
unet.build()
unet.summary()

# %%
# Train against clean pulse traces
# --------------------------------
history = unet.fit(
    dataset.signals,
    dataset.clean_signals[..., None],
    config=TrainingConfig(
        epochs=20, batch_size=64, validation_split=0.2, seed=42, verbose=0
    ),
)

# %%
# Plot training history
# ---------------------
unet.plot_model_history()

# %%
# .. only:: training_previews
#
#    .. figure:: /_static/training/classifier_autoencoder.png
#       :alt: U-Net training and validation curves by epoch.
#
#       U-Net training and validation curves by epoch.

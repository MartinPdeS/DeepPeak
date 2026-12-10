"""
Train a detector on weak pulses beside strong ones
==================================================

Build a WaveNet training set that includes close pairs, isolated pulses, and
blanks. Choose the score threshold on validation traces, then measure how
often the trained detector resolves both centers on a fresh test set.
Install ``DeepPeak[ml]`` to run the example.
"""

# sphinx_gallery_thumbnail_path = '_static/training/train_close_pairs.png'

# %%
# Sample the difficult cases explicitly
# -------------------------------------
# Each batch contains equal numbers of blanks, singles, and weak/strong pairs.
# Pair spacing ranges from 6 to 24 samples; the Gaussian source width is
# 5 samples (standard deviation). Randomly reversing the amplitude order
# exposes the model to a weak pulse on either side of its neighbour.
import matplotlib.pyplot as plt
import numpy as np
from scipy.signal import find_peaks
from DeepPeak.models import TrainingConfig, WaveNet, WeightedBinaryCrossentropy

samples = np.arange(128)


def make_traces(*, per_group, seed):
    """Return channel-last inputs, localization targets, and true sample indices."""
    rng = np.random.default_rng(seed)
    signals, targets, centers_by_trace = [], [], []
    for count in rng.permutation(np.repeat([0, 1, 2], per_group)):
        start = rng.integers(20, 84)
        centers = np.array([start, start + rng.integers(6, 25)])[:count]
        strong = rng.uniform(0.8, 1.2)
        heights = np.array([strong, strong * rng.uniform(0.25, 0.6)])[:count]
        offsets = samples - centers[:, None]
        clean = (rng.permutation(heights)[:, None] * np.exp(-0.5 * (offsets / 5) ** 2)).sum(axis=0)
        signals.append(clean + rng.normal(0, 0.035, samples.size))
        targets.append(np.max(np.exp(-0.5 * (offsets / 1.5) ** 2), axis=0, initial=0))
        centers_by_trace.append(centers)
    return (np.asarray(signals, dtype="float32")[..., None],
            np.asarray(targets, dtype="float32")[..., None], centers_by_trace)


train_x, train_y, _ = make_traces(per_group=256, seed=21)
valid_x, valid_y, valid_centers = make_traces(per_group=64, seed=22)
test_x, _, test_centers = make_traces(per_group=64, seed=23)

# %%
# Train on event locations
# ------------------------
# Each target has a unit-height bump centered on every event, including the
# weak ones. The sigmoid output is a location score. The loss gives extra
# weight to event samples, which occupy a small fraction of each trace.
model = WaveNet(sequence_length=128, num_filters=16, num_dilation_layers=4,
                kernel_size=3, output_activation="sigmoid",
                loss=WeightedBinaryCrossentropy(alpha=6), seed=24)
model.fit(train_x, train_y, validation_data=(valid_x, valid_y),
          config=TrainingConfig(epochs=18, batch_size=32, patience=4, seed=24, verbose=0))

# %%
# Select an operating threshold on validation traces
# --------------------------------------------------
# A trace succeeds when the event count is correct and every sorted center is
# within three samples of truth. This gives credit for rejecting a blank,
# retaining a single, or resolving both members of a pair without extra events.
def correct_traces(*, scores, centers, threshold):
    """Check exact counts and center locations for every trace."""
    correct = []
    for score, truth in zip(scores, centers):
        detected, _ = find_peaks(score, height=threshold, distance=4)
        correct.append(len(detected) == len(truth) and np.all(np.abs(detected - truth) <= 3))
    return np.asarray(correct)


thresholds = np.linspace(0.1, 0.9, 17)
validation_scores = model.predict(valid_x)[..., 0]
accuracy = [correct_traces(scores=validation_scores, centers=valid_centers, threshold=t).mean()
            for t in thresholds]
threshold = thresholds[np.argmax(accuracy)]
print(f"Selected location-score threshold: {threshold:.2f}")

# %%
# Measure resolution on independent traces
# ----------------------------------------
# Keep the threshold fixed. Read the pair counts alongside the isolated-pulse
# and blank results: a detector that routinely splits single pulses can
# otherwise appear to resolve many pairs.
scores = model.predict(test_x)[..., 0]
correct = correct_traces(scores=scores, centers=test_centers, threshold=threshold)
counts = np.array([len(c) for c in test_centers])
spacing = np.array([c[1] - c[0] if len(c) == 2 else 0 for c in test_centers])
for label, mask in [("Blanks", counts == 0), ("Singles", counts == 1),
                    ("Pairs 6–12 samples apart", (spacing >= 6) & (spacing <= 12)),
                    ("Pairs 13–24 samples apart", spacing >= 13)]:
    print(f"{label}: {correct[mask].sum()}/{mask.sum()} traces correct")

index = np.flatnonzero((spacing >= 6) & (spacing <= 12))[0]

# %%
figure, (signal_axis, score_axis) = plt.subplots(2, 1, sharex=True, figsize=(8, 4), layout="constrained")
signal_axis.plot(samples, test_x[index, :, 0], color="0.3")
signal_axis.set_ylabel("Signal (V)")
score_axis.plot(samples, scores[index], label="Location score")
score_axis.axhline(threshold, color="C1", linestyle="--", label="Validation threshold")
for center in test_centers[index]:
    score_axis.axvline(center, color="0.5", linestyle=":", label="True center" if center == test_centers[index][0] else None)
score_axis.set(xlabel="Sample index", ylabel="Score", ylim=(0, 1.05))
score_axis.legend()
plt.show()

# %%
# .. only:: training_previews
#
#    .. figure:: /_static/training/train_close_pairs.png
#       :alt: Noisy two-pulse trace above the predicted location scores, threshold, and true centers.
#
#       In the seeded CPU run, both centers were resolved on 23 of 27 closely spaced
#       test pairs and 37 of 37 wider pairs. All 64 blanks and all 64 singles had the
#       correct count and locations.

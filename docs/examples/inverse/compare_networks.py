"""
Compare three neural deconvolution models
=========================================

How well can a network separate two pulses under one maximum? Compare the
unrolled CNN, U-Net and set predictor on the same simulated measurements.
All three use bundled weights with Gaussian refinement disabled.
"""

# %%
# Load the pretrained networks
# ----------------------------
# Each trial has two pulses with heights 150 and 105 mV and a Gaussian
# sigma of five samples. Use the same noise and sub-sample shift for
# all three networks at each separation.
import matplotlib.pyplot as plt
import numpy as np
import DeepPeak as dp
from TypedUnit import ureg

rng = np.random.default_rng(905)
samples = np.arange(128)
gaps = np.arange(4, 15, 2)
trials = 32
kernel = dp.kernels.Gaussian(sigma=5, amplitude=150 * ureg.mV)
models = {"Unrolled CNN": "unrolled", "U-Net": "unet", "Set predictor": "set"}
detectors = [dp.detectors.NeuralDeconvolution(model=name, kernel=kernel, refine=False) for name in models.values()]

# %%
# Deconvolve one overlapping signal
# ---------------------------------
# Two Gaussian pulses arrive at 30 and 34 µs. Their common standard
# deviation is 2.5 µs, so their sum has one maximum. Give each network
# the same 128 samples with 5.25 mV RMS Gaussian noise. Only the plot
# uses the true centers and heights to evaluate the predictions.
centers = np.array([60, 68])
heights_mv = np.array([150, 105])
shapes = np.exp(-0.5 * ((samples[:, None] - centers) / 5) ** 2)
noise_mv = np.random.default_rng(42).normal(0, 5.25, samples.size)
voltage_mv = shapes @ heights_mv + noise_mv
trace = dp.Trace(signal=voltage_mv * ureg.mV, sampling_rate=2 * ureg.MHz)
time_us = trace.time.m_as("us")

# %%
# Inspect the deconvolved event trains
# ---------------------------------------
# DeepPeak decodes network predictions into a sparse list of events.
# Plot each event directly at its fractional arrival time. Stem height
# is the estimated pulse amplitude in mV. No pulse shape is applied here.
# Dashed stems and open circles show the simulated events for comparison.
predictions = [trace.detect(detector) for detector in detectors]
figure, axes = plt.subplots(4, 1, figsize=(9, 8), sharex=True)
figure.subplots_adjust(left=0.1, right=0.97, top=0.89, bottom=0.085, hspace=0.18)
figure.suptitle("From one overlapping signal to two events", fontsize=17, weight="bold", y=0.985)
axes[0].plot(time_us, voltage_mv, color="#172745", linewidth=2)
axes[0].fill_between(time_us, voltage_mv, color="#647799", alpha=0.12)
axes[0].set_ylim(-15, 215)
axes[0].text(0.02, 0.79, "Noisy input", transform=axes[0].transAxes, weight="bold", fontsize=12)
for axis, label, events in zip(axes[1:], models, predictions):
    arrivals = events.times.m_as("us")
    amplitudes = events.amplitudes.m_as("mV")
    axis.vlines(time_us[centers], 0, heights_mv, color="#59677a", linestyle="--", linewidth=1.6)
    axis.scatter(time_us[centers], heights_mv, facecolors="white", edgecolors="#59677a", s=105, linewidths=1.6, zorder=3, label="True events")
    axis.vlines(arrivals, 0, amplitudes, color="#6a39c7", linewidth=3)
    axis.scatter(arrivals, amplitudes, color="#6a39c7", s=40, zorder=4, label="NN estimates")
    for arrival, amplitude in zip(arrivals, amplitudes):
        axis.annotate(f"{arrival:.2f} µs, {amplitude:.0f} mV", (arrival, amplitude), xytext=(-12, 0) if arrival < 32 else (34, 0), textcoords="offset points", ha="right" if arrival < 32 else "left", va="center", color="#52279b")
    axis.text(0.02, 0.79, label, transform=axis.transAxes, weight="bold", fontsize=12)
    axis.set_ylim(-6, 185)
    axis.set_yticks([0, 50, 100, 150])

for axis in axes:
    axis.spines[["top", "right", "left"]].set_visible(False)
    axis.set_axisbelow(True)
    axis.grid(axis="y", alpha=0.2)
    axis.tick_params(length=0, pad=6)
    axis.set_xlim(20, 44)
axes[-1].set_xticks(np.arange(20, 45, 2))
axes[-1].set_xlabel("Time (µs)", labelpad=8)
figure.supylabel("Amplitude (mV)", x=0.015)
figure.legend(*axes[1].get_legend_handles_labels(), loc="upper center", ncols=2, bbox_to_anchor=(0.5, 0.949), frameon=False, fontsize=11)
plt.show()

# %%
# Reconstruct the measured waveform
# ----------------------------------
# Draw each pulse from the network's predicted center, height and width.
# The dark curve sums the components in that panel. Crosses mark the
# true component peaks, which are lower than the overlapping signal.
figure, axes = plt.subplots(2, 2, figsize=(11, 7), sharex=True, sharey=True)
figure.subplots_adjust(left=0.085, right=0.98, bottom=0.1, top=0.82, hspace=0.36, wspace=0.09)
figure.suptitle("Two overlapping pulses, three neural networks", fontsize=18, weight="bold", y=0.985)
colors = ["#7040c9", "#d34b26"]
for panel, axis in enumerate(axes.flat):
    if panel == 0:
        label = "Simulated truth"
        components = shapes * heights_mv
        amplitudes = heights_mv
    else:
        label = list(models)[panel - 1]
        events = predictions[panel - 1]
        amplitudes = events.amplitudes.m_as("mV")
        offsets = samples[:, None] - events.positions
        components = amplitudes * np.exp(-0.5 * (offsets / events.widths) ** 2)
        print(label, "arrival times (µs)", events.times.m_as("us").round(2))
        print(label, "amplitudes (mV)", amplitudes.round(1))

    axis.plot(time_us, voltage_mv, color="#9aa5b5", linewidth=1.5, label="Noisy input")
    axis.plot(time_us, components.sum(axis=1), color="#18243c", linewidth=2, label="Pulse sum")
    for number, pulse in enumerate(components.T):
        color = colors[number % len(colors)]
        axis.fill_between(time_us, pulse, color=color, alpha=0.13)
        axis.plot(time_us, pulse, color=color, linewidth=2.2, label=f"Pulse {number + 1}")
    axis.scatter(time_us[centers], heights_mv, color="#18243c", marker="x", s=65, linewidths=2, zorder=5, label="True peaks")
    axis.set_title(label, loc="left", weight="bold", fontsize=13, pad=9)
    values = " / ".join(f"{value:.0f}" for value in amplitudes)
    axis.set_title(f"{values} mV", loc="right", fontsize=11, color="#435069", pad=9)
    axis.set(xlim=(20, 44), ylim=(-15, 215), xticks=np.arange(20, 45, 4))
    axis.spines[["top", "right"]].set_visible(False)
    axis.grid(axis="y", alpha=0.18)
    axis.set_axisbelow(True)

figure.legend(*axes[0, 0].get_legend_handles_labels(), loc="upper center", bbox_to_anchor=(0.5, 0.939), ncols=5, frameon=False, fontsize=11)
figure.supxlabel("Time (µs)", y=0.02)
figure.supylabel("Voltage (mV)", x=0.01)
plt.show()

# %%
# U-Net places both peaks close to the true times in this example.
# The unrolled CNN underestimates the second height and the set predictor
# places the second peak early. Repeat across noise realizations and
# separations before drawing conclusions about resolution.

# %%
# Count correctly resolved pairs
# ------------------------------
# Require exactly two events and match them in arrival order. Both
# positions must lie within two samples of their true centers.
successes = np.zeros((len(detectors), len(gaps)), dtype=int)
for column, gap in enumerate(gaps):
    for trial in range(trials):
        truth = rng.uniform(56, 72) + np.array([-gap / 2, gap / 2])
        shapes = np.exp(-0.5 * ((samples[:, None] - truth) / 5) ** 2)
        signal_mv = shapes @ [150, 105] + rng.normal(0, 5.25, samples.size)
        trace = dp.Trace(signal=signal_mv * ureg.mV, sampling_rate=2 * ureg.MHz)
        for row, detector in enumerate(detectors):
            positions = np.sort(trace.detect(detector).positions)
            if positions.size == 2 and np.all(abs(positions - truth) <= 2):
                successes[row, column] += 1

# %%
# Read the resolution curves
# --------------------------
# One trial changes the result by about three percentage points. This
# small comparison measures localization under one noise model. It does
# not measure height accuracy or false splits on single-pulse controls.
figure, axis = plt.subplots(figsize=(7, 3.6), layout="constrained")
for label, counts, style in zip(models, successes, ["o-", "s--", "^:"]):
    print(label, "pairs resolved out of", trials, counts)
    axis.plot(gaps, 100 * counts / trials, style, linewidth=2, label=label)
axis.set(
    xlabel="Pulse separation (samples)",
    ylabel="Pairs resolved (%)",
    xticks=gaps,
    ylim=(-5, 105),
)
axis.legend(frameon=False)
plt.show()

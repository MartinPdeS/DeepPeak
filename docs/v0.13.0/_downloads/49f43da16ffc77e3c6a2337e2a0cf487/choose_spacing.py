"""
Choose a tap spacing for broad pulses
=====================================

Compare two hardware configurations on identical single-pulse controls.
The objective is to return exactly one event near each known arrival.
"""

import matplotlib.pyplot as plt
import numpy as np
import DeepPeak as dp

rng = np.random.default_rng(902)
ticks = np.arange(384)
widths = np.arange(22, 37, 2)
trials = 64
pipelines = [dp.fpga.Pipeline(spacing=spacing) for spacing in (6, 7)]
recovery = np.zeros((len(pipelines), len(widths)))
for column, sigma in enumerate(widths):
    centers = rng.uniform(180, 204, (trials, 1))
    heights = rng.uniform(1600, 5500, (trials, 1))
    pulses = heights * np.exp(-0.5 * ((ticks - centers) / sigma) ** 2)
    adc = np.rint(pulses + rng.normal(0, 160, pulses.shape)).astype(np.int16)

    # Concatenate windows with quiet edges into one continuous ADC stream.
    for row, pipeline in enumerate(pipelines):
        words = pipeline.run(adc=adc.ravel())
        peaks = words["event"]
        window, index = np.divmod(words["index"][peaks], ticks.size)
        position = index + words["offset"][peaks] * pipeline.spacing / 4096
        close = np.abs(position - centers[window, 0]) <= 12
        counts = np.bincount(window, minlength=trials)
        matched = np.bincount(window[close], minlength=trials)
        recovery[row, column] = 100 * np.mean((counts == 1) & (matched == 1))

# %%
# Compare exact recovery and latency
# ----------------------------------
# Each point summarizes 64 synthetic windows. An extra event, a missing
# event or an error over 12 ticks counts as a failure. The weights stay
# fixed. Test overlapping pairs separately before choosing a configuration.
figure, axis = plt.subplots(figsize=(7, 3.6), layout="constrained")
for pipeline, rates, color in zip(pipelines, recovery, ["#563aae", "#c11e54"]):
    axis.plot(
        widths,
        rates,
        "o-",
        color=color,
        label=f"Spacing {pipeline.spacing} · {pipeline.latency} clocks",
    )
axis.set(xlabel="Gaussian sigma (ticks)", ylabel="Exact recovery (%)", ylim=(-3, 105))
axis.legend(loc="lower left")
plt.show()

"""
Trace a gap in the ADC stream
==============================

Mark 24 samples as missing in a 512-clock capture. Check whether the gap
pauses the sample counter or shifts the output for later samples.
"""

import matplotlib.pyplot as plt
import numpy as np
import DeepPeak as dp

ticks = np.arange(512)
adc = np.rint(200 + 4096 * np.exp(-0.5 * ((ticks - 340) / 28) ** 2)).astype(np.int16)
valid = (ticks < 150) | (ticks >= 174)
pipeline = dp.fpga.Pipeline(baseline=200)
words = pipeline.run(adc=adc, valid=valid)
output_ticks = np.flatnonzero(words["valid"])
np.testing.assert_array_equal(output_ticks, ticks[valid] + pipeline.latency)
np.testing.assert_array_equal(words["index"][output_ticks], ticks[valid])

# %%
# Compare the two validity signals
# --------------------------------
# The delayed gap has exactly the same duration. The output also starts
# later because the pipeline must fill before the first result is ready.
figure, axes = plt.subplots(2, 1, figsize=(7, 3.2), sharex=True, layout="constrained")
for axis, mask, delay, label in zip(
    axes, [valid, words["valid"]], [0, pipeline.latency], ["Input", "Output"]
):
    axis.step(
        np.arange(mask.size),
        mask.astype(int),
        where="post",
        color="#563aae",
        linewidth=2,
    )
    axis.axvspan(150 + delay, 174 + delay, color="#c11e54", alpha=0.2)
    axis.set(yticks=[0, 1], ylabel=label, ylim=(-0.1, 1.2))
axes[-1].set_xlabel("Clock tick")
plt.show()

# %%
# The pink intervals mark invalid data. Even valid estimates near a gap
# can be biased because neighboring samples contribute to each convolution.

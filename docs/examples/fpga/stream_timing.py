"""
Measure the delay from input to output
======================================

Feed two Gaussian pulses to the integer model at a nominal 125 MHz.
Separate the estimated arrival time from the clock when it becomes available.
"""

import matplotlib.pyplot as plt
import numpy as np
import DeepPeak as dp

ticks = np.arange(768)
signal = np.exp(-0.5 * ((ticks - 320) / 30) ** 2)
signal += 0.8 * np.exp(-0.5 * ((ticks - 404) / 30) ** 2)
adc = np.rint(4096 * signal).astype(np.int16)
pipeline = dp.fpga.Pipeline(model="unrolled", spacing=6)
words = pipeline.run(adc=adc)
peaks = words["event"]
output_ticks = np.flatnonzero(peaks)
input_ticks = words["index"][peaks]
arrivals = input_ticks + words["offset"][peaks] * pipeline.spacing / 4096
print("Estimated arrivals (µs)", (arrivals / 125).round(3))
print("Core delay (ticks)", output_ticks - input_ticks)

# %%
# Follow each event through the core
# ----------------------------------
# The delay is measured from the integer sample index. The fractional
# correction refines the arrival estimate without changing output timing.
figure, axis = plt.subplots(figsize=(7, 3.5), layout="constrained")
axis.plot(ticks, adc, color="#563aae", label="ADC input")
axis.scatter(
    input_ticks, words["height"][peaks], color="#c11e54", label="Estimated height"
)
for start, stop, height in zip(input_ticks, output_ticks, words["height"][peaks]):
    axis.annotate(
        "",
        (stop, height),
        (start, height),
        arrowprops={"arrowstyle": "->", "color": "#007d78"},
    )
axis.scatter(
    output_ticks,
    words["height"][peaks],
    marker="s",
    color="#007d78",
    label="Output ready",
)
axis.set(xlabel="Clock tick", ylabel="ADC counts", xlim=(200, 680), ylim=(-100, 6700))
axis.legend(loc="upper right")
plt.show()

# %%
# Each arrow spans 124 clocks. At the target clock rate this is 992 ns.
# Achieving that clock rate requires a timing check on the chosen FPGA.

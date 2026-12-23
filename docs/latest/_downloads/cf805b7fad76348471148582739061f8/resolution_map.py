"""
Map resolution across widths and gaps
=====================================

Each cell uses 20 synthetic doublets with independent timing offsets and
white noise of RMS 0.035 reference units. The smaller pulse has 70 percent
of the larger height. Count a success only when both times are within two
samples and both heights within ten percent, with no extras.
"""

import matplotlib.pyplot as plt
import DeepPeak as dp

study = dp.Benchmark(
    models=[dp.models.Waveform(), dp.models.WaveformTiny()],
    separation=(4, 6, 8, 10, 12, 14),
    pulse_width=(4, 4.5, 5, 5.5, 6),
    trials=20,
    seed=44480,
)
report = study.run()
report.heatmap(model="standard")
report.plot_resolution()
plt.show()

Compact pulse detector
======================

Use ``dp.detectors.Compact()`` to locate positive pulses on a CPU. It loads
a 13,744-byte archive of quantized weights and calibration curves with
NumPy. TensorFlow is only needed to retrain the network or reproduce the
comparison with the four general-purpose Keras checkpoints. Compact is
experimental and requires DeepPeak 0.8.0 or later.

Measure a doublet
-----------------

Two pulses have heights of 150 and 120 mV and standard deviations of four
samples. At 2 MHz, the centers are 5.5 µs apart. The detector expects
isolated heights of roughly 0.35 to 1.45 model units. Set a fixed scale
from an instrument reference before applying it to recordings.

.. code-block:: python

   import numpy as np
   import DeepPeak as dp
   from TypedUnit import ureg

   samples = np.arange(128)
   first = np.exp(-0.5 * ((samples - 58) / 4) ** 2)
   second = np.exp(-0.5 * ((samples - 69) / 4) ** 2)
   trace = dp.Trace(signal=(150 * first + 120 * second) * ureg.mV, sampling_rate=2 * ureg.MHz)
   detector = dp.detectors.Compact(amplitude_scale=150 * ureg.mV)
   events = trace.detect(detector)
   print(events.times.m_as("us").round(2))  # approximately 29.00 and 34.48
   print(events.confidence)

For long recordings use ``detector.stream(source=trace, chunk_size=8192)``.
Positions are absolute sample offsets. Keep at least 19 samples of context
for the 18-sample convolution radius and local maximum check. Stream the
signal with the same scale in each chunk.

When to use sparse fusion
-------------------------

With ``sparse=True``, a nonnegative sparse deconvolution of the baseline
corrected trace adds 1.5 to neural logits within two samples of a sparse
peak. It assumes Gaussian sigma five samples and pads both ends with 32
zeros. The inverse filter depends on the window, so changing chunk boundaries
can change the result. Use full traces for comparisons.

.. list-table:: Event F1 on held-out simulations
   :header-rows: 1

   * - Detector
     - Mixed pulses
     - Gaussian doublet grid
   * - Compact
     - 0.796
     - 0.701
   * - Compact with sparse fusion
     - 0.787
     - 0.717
   * - Sparse deconvolution
     - 0.714
     - 0.742
   * - Low-SNR
     - 0.727
     - 0.512
   * - Overlap
     - 0.724
     - 0.591
   * - General
     - 0.717
     - 0.475
   * - Adaptive prominence
     - 0.599
     - 0.486

Mixed pulses use 1,024 traces from the training simulator with fresh
randomness (seed 7404). Compact precision was 0.822 and recall 0.772.
Matched mean absolute errors were 0.627 samples in time and 0.130 model
units in height. The 95% F1 interval was 0.781 to 0.811 over 1,000 whole-trace
bootstrap resamples (seed 7405). It excludes retraining variability.
The doublet column averages the 25 cells in :doc:`benchmarks` with a
fresh seed of 7406 and 24 traces per cell. Both columns use one-to-one
matching within two samples. Baselines use fixed settings. The standalone
sparse method subtracts the trace median.

On the original five-sample-tolerance benchmark, General still has the
edge at 11-sample Gaussian spacing (F1 0.970 versus 0.879 for Compact).
At the highest noise level Compact reached 0.850 versus 0.599 for General.
Choose a detector on validation traces representative of your experiment.

Training and calibration
------------------------

Each network sees the same stream of one million fresh 128-sample traces
(seed 7401). Each trace has up to four pulses. Over the first 40% of
training the minimum spacing decreases from 19 to 3 samples and noise
increases. The simulator mixes Gaussian, Lorentzian and asymmetric pulses,
drifting backgrounds, electronic white noise, correlated noise, Poisson
counting noise, quantization and empty traces. Pulse widths range from
2.5 to 7 samples. The loss combines event detection, fractional position,
height, width, baseline, height scale and clean waveform reconstruction
at labelled centers. The displayed width is a shape scale. The standard
``Events.reconstruct()`` still assumes Gaussian pulses.

Two residual networks with 8 and 16 channels competed on 512 validation
traces (seed 7402). We quantized each convolution kernel to signed eight-bit
weights per output channel and retained float32 biases and computation.
The 16-channel model won by neural F1 (0.812 versus 0.804). Its float32
version scored 0.811 at the same threshold. Validation selected cutoffs of
0.65 for Compact and 0.90 for fusion from 0.10 to 0.90 in steps of 0.05.

Isotonic regression fitted on another 1,024 traces (seed 7403) maps retained
scores to the observed frequency of a match within two samples. Ten-bin
expected calibration error fell from 0.063 to 0.010 on the mixed test set.
These estimates depend on noise and event prevalence. The predicted height
scale in ``events.uncertainty`` has no guaranteed coverage.

Transfer checks
---------------

Neither local recording contributed to training or selection of the packaged
model. Both files are from one run. Each check used the first 500,000 samples
at 125 MHz, median subtraction, a 0.15 V scale and polyphase downsampling
by six. The reference used 35 mV prominence and a minimum width of five
original samples. Pairs were matched within 96 ns.

* At 1000× dilution, Compact found 31 events and prominence found 36.
  Thirty were paired.
* At 300× dilution, Compact found 109 events and prominence found 145.
  Of these, 108 were paired.

These are unlabelled agreement checks. Missed events and false alarms
require independently annotated recordings. Keep acquisitions and
instruments separate when splitting data for future validation.

Reproduce the study
-------------------

From a development checkout with the ML extra installed, choose a fresh
output directory. Both candidates and all fitted settings stay in that
directory. Training can vary across hardware and numerical libraries.

.. code-block:: console

   python tools/train_next.py --output build/compact
   python tools/evaluate_next.py --run build/compact
   python tools/compact_transfer.py --data data/run_5_ref

The last command needs the local files and evaluates the packaged detector.
Load a newly trained candidate with
``dp.detectors.Compact(path="build/compact/compact.npz")``.
For a separate experiment, ``--profile`` accepts a training-only 125 MHz
CSV with Time in milliseconds and Channel A in volts. Its empirical template
adds a fourth simulated family with parameter supervision only. Keep the
profile acquisition out of subsequent experimental tests.

:download:`Download the benchmark results and training settings <benchmarks/compact.json>`.

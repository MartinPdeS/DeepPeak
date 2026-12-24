Neural deconvolution
====================

For one amplitude per sample, see :doc:`waveform`. For event estimates,
try :doc:`direct neural inference <gallery/inverse/apply_neural_deconvolution>`,
:doc:`neural inference with fitting <gallery/inverse/recover_doublet>` or
:doc:`a comparison of the three networks <gallery/inverse/compare_networks>`.
All three examples use the pretrained weights included in DeepPeak.

When one measured maximum may contain several events, start with an
isolated reference pulse. Estimate its Gaussian standard deviation in
samples or time and its typical height. The experimental unrolled model
uses this width to propose individual events. The default fit then adjusts
their centers and amplitudes while preserving the number of proposals.
For uncertain widths, see :doc:`pulse_width` for calibration and adaptive fitting.

.. image:: benchmarks/inverse.svg
   :alt: At eight samples both centers are recovered reliably. At four samples a wider single pulse can also explain the measurement.

Try a doublet
-------------

At 2 MHz, a 2.5 µs standard deviation spans five samples. The simulated
pulses below have heights 150 and 105 mV and arrive four microseconds apart.
Use the same reference scale for every trace from a given instrument.

.. code-block:: python

   import numpy as np
   import DeepPeak as dp
   from TypedUnit import ureg

   samples = np.arange(128)
   first = np.exp(-0.5 * ((samples - 60) / 5) ** 2)
   second = np.exp(-0.5 * ((samples - 68) / 5) ** 2)
   noise = np.random.default_rng(42).normal(0, 0.035, 128)
   trace = dp.Trace(signal=(first + 0.7 * second + noise) * 150 * ureg.mV,
                    sampling_rate=2 * ureg.MHz)
   kernel = dp.kernels.Gaussian(sigma=2.5 * ureg.us, amplitude=150 * ureg.mV)
   detector = dp.detectors.NeuralDeconvolution(model="unrolled", kernel=kernel)
   events = trace.detect(detector)
   print(events.times.m_as("us"))
   print(events.amplitudes.m_as("mV"))
   print(events.ambiguous)
   figure = events.plot()

Expect centers near 30 and 34 µs. Set ``refine=False`` to inspect the
network's estimates directly. In this mode the model estimates widths,
assumes a zero background and skips the fit diagnostics. The scores are
uncalibrated. All three detectors run with NumPy and SciPy on a CPU.

Interpreting the warning
------------------------

A convincing sum can hide an incorrect count. For an isolated fitted pair
initially within three nominal standard deviations, DeepPeak also fits
a single pulse with adjustable width. It marks both events ambiguous if
that simpler model has an equal or lower Bayesian information criterion.
This comparison assumes independent Gaussian residuals. The fit also
flags numerical degeneracy and active bounds. Flags leave the fitted
count intact. Inspect the trace and check the reference width before
interpreting the individual amplitudes.

On a separate check of 100 single pulses of sigma six, supplying sigma
five caused 83 false splits. The fit flagged 71 of them, leaving 12
unflagged overcounts. In 100 correctly specified single-pulse controls
there were no false splits. None of the 100 noise-only controls produced
an unrolled detection. These controls cover one noise level.

Recovery benchmark
------------------

The figure uses the original doublet experiment (seed 814, 100 trials per
spacing, unit and 0.7 heights, sigma five, independent Gaussian noise
of standard deviation 0.035). The examples above the chart reuse seed 42.
The table uses fresh noise and randomly shifted centers (seed 98403).
A success requires exactly two detections, each within two samples of
its own center under one-to-one matching. Every column uses all 100
trials at each spacing as its denominator.

.. list-table:: Correct pairs per 100 trials
   :header-rows: 1

   * - Spacing
     - Neural only
     - Neural + fit
     - Correct and unflagged after fitting
   * - 4 samples
     - 92
     - 89
     - 1
   * - 6 samples
     - 100
     - 100
     - 53
   * - 8 samples
     - 100
     - 100
     - 98

For 100 successes in 100 independent trials, the 95% Wilson interval
is approximately 96.3% to 100%. This interval excludes retraining and
instrument variation. The two-sample tolerance is generous for tight
pairs. In the four-sample confirmation cell, fitted matched height mean
absolute error was 0.222 amplitude units, compared with 0.031 at eight
samples. The detector also recovered all centers on 98 of 100 random
doublets and 64 of 100 random triplets with known sigma from 2 to 20
samples and matching tolerance 0.4 sigma. These simulations do not
establish accuracy on experimental recordings.

:download:`Download all counts, flags and matched errors <benchmarks/inverse.csv>`.

Architecture and training
-------------------------

All networks see windows of 64 normalized samples at five samples per
nominal sigma. The supplied width controls resampling, with low-pass
filtering before downsampling. Dense predictions are blended across
window boundaries before peak detection. Very short traces, edges, large
baseline offsets and a changing pulse shape require extra care.

* **unrolled** uses five nonnegative residual updates. Each update
  learns a correction matrix and bias. A fixed Gaussian operator maps
  the new impulses into a waveform to compute the next residual. A
  convolutional head reads the intermediate estimates.
* **unet** combines three temporal scales with skip connections.
* **set** predicts 20 slots supervised in time order. It is an experimental
  comparator. It frequently splits tall single pulses.

The training stream (seed 8230) generates zero to twenty events with a
curriculum emphasizing close pairs and triplets, sub-sample shifts,
unequal heights, variable widths, baseline variation, Gaussian, correlated
and Poisson noise, and quantization. It includes Gaussian, Lorentzian and
asymmetric shapes. The optional training-only empirical template is an odd
length NumPy array centered at its maximum on the normalized grid. No local
recording contributed to these weights.

Loss terms cover classification, position, amplitude, width, count,
nominal waveform reconstruction and a sparsity penalty on uncertain
activations. The reconstruction target is the nominal Gaussian response,
even when the input shape differs. The dense heads use a first-order
approximation to fractional shifts. A separate 1,000-trace validation
set (seed 8232) selects score cutoffs by event F1 before fitting.
The unrolled network scored 0.939 at 0.25, U-Net 0.944 at 0.225 and
the ordered model 0.725 at 0.40. Their training budgets differ.

Reproduce from a checkout with the ML extra
-------------------------------------------

.. code-block:: console

   python tools/train_inverse.py --output build/inverse --model unrolled --count 5000000
   python tools/train_inverse.py --output build/inverse --model unet --count 1000000
   python tools/train_inverse.py --output build/inverse --model set --count 1000000
   python tools/export_inverse.py --run build/inverse
   python tools/benchmark_inverse.py --weights build/inverse --output build/inverse/results.csv
   python tools/plot_inverse.py

The exporter checks TensorFlow and NumPy predictions on identical inputs.
Load a new model with ``path="build/inverse/inverse-unrolled.npz"``.
By default the benchmark uses packaged weights and the plot reads the
checked-in benchmark table. Training used TensorFlow 2.20 and NumPy 2.2.6.
Floating-point behavior can vary across platforms.

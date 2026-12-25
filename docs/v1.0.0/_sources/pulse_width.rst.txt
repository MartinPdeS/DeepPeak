When the pulse width is uncertain
=================================

A pulse wider than the assumed Gaussian can look like two narrower events.
If your instrument response stays stable, **calibrate on separate isolated
pulses** at the same sampling rate. Use adaptive fitting when widths drift
between groups or no reference is available. If you already know the width,
supply it directly to :doc:`inverse`.

Calibrate once per acquisition setting
--------------------------------------

This example simulates 25 independent reference pulses of sigma six samples
at 2 MHz. The target trace contains two events eight samples apart. The fixed
amplitude scale of 150 mV sets the neural input scale independently of the
width estimate.

.. code-block:: python

   import numpy as np
   import DeepPeak as dp
   from TypedUnit import ureg

   rng = np.random.default_rng(92106)
   samples = np.arange(128)
   centers = rng.uniform(40, 88, (25, 1))
   heights = rng.uniform(0.6, 1.4, (25, 1))
   controls = heights * np.exp(-0.5 * ((samples - centers) / 6) ** 2)
   controls += rng.normal(0, 0.035, controls.shape)
   kernel = dp.kernels.Gaussian.from_isolated(
       signals=controls * 150 * ureg.mV,
       amplitude=150 * ureg.mV,
   )

   first = np.exp(-0.5 * ((samples - 60) / 6) ** 2)
   second = np.exp(-0.5 * ((samples - 68) / 6) ** 2)
   target = (first + 0.7 * second) * 150 * ureg.mV
   trace = dp.Trace(signal=target, sampling_rate=2 * ureg.MHz)
   events = trace.detect(dp.detectors.NeuralDeconvolution(kernel=kernel))
   print(round(kernel.sigma, 2))  # 5.96 samples
   print(events.times.m_as("us"))
   print(events.ambiguous)

Use one baseline-to-baseline pulse per row. The fit estimates a center,
height, constant background and width. A usable pulse needs three fitted
standard deviations of margin on each side and a residual RMS no larger
than 12% of fitted height. At least three rows and a majority of the input
must pass. The returned sigma is the median of those fits, in samples.
Recalibrate after changing sampling rate, filtering or instrument settings.
Keep calibration acquisitions separate from evaluation acquisitions.

Fit local widths without a control
-----------------------------------

.. code-block:: python

   adaptive = dp.detectors.NeuralDeconvolution(
       kernel=dp.kernels.Gaussian(sigma=5, amplitude=150 * ureg.mV),
       width_mode="adaptive",
   )
   local = trace.detect(adaptive)
   print(local.metadata["proposal_count"], len(local))
   print(local.widths, local.ambiguous)

The network still uses the nominal width to find candidates. Adaptive
refinement fits a common width between 0.5 and 1.5 times the nominal value
within each group. A gap above ten nominal sigmas starts a new group.
For a single proposal, it also tries a pair. For two to four proposals,
it compares progressively smaller counts by merging the closest neighbors
for initialization. Crowded or undersampled groups fall back to fixed
widths and are flagged.

The fit compares the Bayesian information criterion (BIC) on identical
samples. It takes the smallest count within six BIC points of the minimum
and flags competing counts within this margin. This conservative choice
can merge close doublets. Conditional height errors assume independent
Gaussian residuals. A changed count has no direct neural score, so its
scores are NaN. No proposals means no fit. The network weights and default
fixed-width mode are unchanged.

Width sensitivity study
-----------------------

.. image:: benchmarks/width.svg
   :alt: Isolated calibration preserves doublet recovery across widths. Adaptive fitting prevents most single-pulse splits but loses close pairs.

The unrolled model was evaluated on identical traces for all three methods.
Each width from three through seven samples has 100 new single pulses and
300 doublets, split evenly over gaps of six, eight and ten samples. Single
heights range from 0.35 to 1.7. Doublet heights are 1.0 and 0.7. Gaussian
noise has standard deviation 0.035. A correct count requires all centers
within two samples of their true positions. Flagged estimates are included.

.. list-table:: Performance across the five simulated widths
   :header-rows: 1

   * - Method
     - False splits out of 500 singles
     - Correct pairs out of 1,500
     - Correct pairs without flags
   * - Fixed sigma five
     - 178
     - 1,048
     - 690
   * - Adaptive fit
     - 1
     - 1,111
     - 1,025
   * - Isolated calibration
     - 3
     - 1,493
     - 1,237

With true sigma six and a six-sample gap, adaptive fitting recovered only
two of 100 doublets. Calibration recovered 99, of which 26 passed the
ambiguity checks. Accurate positions alone do not establish that the
measurement uniquely resolves two events.

The intervals in the figure condition on one calibration set per width.
The simulations assume a common shape and width for both components.
They do not measure performance on real instruments or unequal-width
blends. The earlier 83-split control is reported separately in the CSV
as ``previous_control`` and excluded from the totals.

:download:`Download the width sensitivity table <benchmarks/width.csv>`.
Regenerate the results from a development checkout with

.. code-block:: console

   python tools/benchmark_width.py --output docs/source/benchmarks/width.csv
   python tools/plot_width.py

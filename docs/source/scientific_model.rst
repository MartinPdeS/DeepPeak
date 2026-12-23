Offline neural deconvolution
============================

:doc:`See three networks on the same overlapping signal <gallery/inverse/scientific>`.
Choose the response before examining the unknown events. Use the adaptive
network when isolated reference pulses vary in width or show a small tail.
Use the Gaussian checkpoint when independent controls establish a stable
Gaussian width. Both run locally on NumPy with bundled weights.

.. code-block:: python

   import DeepPeak as dp
   from TypedUnit import ureg

   trace = dp.Trace.from_csv("measurement.csv", time_unit="s", signal_unit="V")
   model = dp.models.Scientific(
       sigma=2.5 * ureg.us, amplitude=150 * ureg.mV,
       noise_std=5.25 * ureg.mV, response="adaptive",
   )
   result = model.deconvolve(trace)
   voltage = result.deconvolved.m_as("mV")
   result.plot(show_uncertainty=True)
   events = result.events

Reading the signal
------------------

The network predicts a nonnegative waveform at every sample. The training
target preserves isolated peak heights and narrows each Gaussian standard
deviation to 26% of its original value. Integrated area changes. The model
can still merge a close pair or split a single broad pulse.

* Compare ``result.initial`` with ``result.deconvolved`` to see the effect
  of eight learned corrections. Neither curve uses event fitting.
* Compare ``result.reconvolved`` to the input. The reconstruction blends
  local forward predictions including their estimated baselines. Multiple
  pulse configurations can give a small residual.
* Inspect ``result.local_width`` in samples and ``result.kernel_at(sample=60)``
  near a strong pulse. The kernel is a representative unit-height response.
  A Gaussian with a variable right flank and a damped oscillation limits
  the shapes the network can represent.
* Event extraction uses maxima of ``result.timing`` and a separate height
  prediction. The timing score is uncalibrated. The sample error band
  estimates the 90th percentile of absolute waveform error. It gives no
  confidence interval for an individual event time or height.

Use an independent calibration with ``dp.Model.pretrained(name="scientific",
instrument=instrument)`` or select ``"scientific-gaussian"``. Nominal widths
of 3 to 40 samples are resampled to five for inference. Extreme scale
changes, saturation and dense mixtures require validation on controls.
The input noise estimate conditions the network within 0.2% to 7.5% of
the reference height. Treat trace edges with caution because windows use
zero padding. For fixed-clock deployment use ``dp.models.Streaming()``
with :doc:`FPGA export <waveform_v4>`.

Training and reproduction
-------------------------

Each checkpoint contains 650,633 floating-point parameters. Ten residual
blocks mix context at scales of four, eight and sixteen samples. Attention
operates at the coarsest scale. Eight shared updates use the difference
between predicted and measured signals and its backprojection. Four
shifted window grids blend the central 32 samples of 64-sample windows.

The adaptive run used 20,000 batches of 64 synthetic windows. The curriculum
introduced weak neighbours, triplets, width errors, asymmetry, ringing,
drift, correlated noise and clipping. The last stage replays eight hard
windows from the preceding batch. Losses cover waveform samples, spectra,
forward predictions, timing, relative height, response parameters and
absolute error quantiles. Gaussian fine-tuning added 5,000 batches
with fixed width and white noise. Neither run used experimental labels.

For training on Apple silicon, install the ``metal`` extra. From the repository
root, train to separate files to preserve the installed checkpoints.
Evaluation reads the bundled files and supports ``--backend mlx``.

.. code-block:: bash

   python tools/train_scientific.py --output adaptive.npz
   python tools/train_scientific.py --gaussian adaptive.npz --steps 5000 --seed 470821 --output gaussian.npz
   python tools/evaluate_scientific.py
   python tools/evaluate_scientific.py --response gaussian
   python tools/evaluate_v3.py --check

Held-out synthetic results
--------------------------

Each row uses 512 trials with true σ of five samples, fractional centers
and independent uniform heights from 0.45 to 1.30 reference units unless
the second height is one quarter of the first. Noise RMS is 0.035.
Joint success requires exactly two events within two samples of their
respective centers and both heights within 10%. Each model uses its own
event readout. V3 and V4 use Precision with ADC quantization. The same
seed and noiseless shapes underlie all four comparisons.

.. csv-table:: Joint success (%)
   :header: "Separation (samples)", "V3", "V4", "Adaptive", "Gaussian"

   "4",23.0,3.3,28.5,31.4
   "6",54.9,42.4,49.0,57.6
   "8",87.5,75.0,77.7,87.7
   "10",96.7,93.6,96.3,97.7
   "8, 4:1 heights",4.1,12.3,41.8,43.6
   "8, σ set to 4.5",47.7,63.5,59.8,8.2
   "8, σ set to 5.5",50.0,46.7,46.3,5.7

At eight samples the Gaussian and V3 joint scores differ by one trial.
The Gaussian model's waveform RMSE falls from 0.0270 before correction to
0.0244 after correction, compared with 0.0275 for V3. Its estimated error
band covers 90.1% of samples above 0.05 target amplitude versus 97.2% for
adaptive. On 512 single pulses the Gaussian and adaptive readouts produced
nine and six extra detections respectively. Neither produced events on
512 blank trials.

**Check the width before choosing Gaussian.** A 10% calibration error
can cause severe false splitting or biased heights. At four-sample
separation the Gaussian network locates both centers in 98.8% of trials
but recovers both heights within tolerance in only 31.4%. These results
describe simulations. The unlabelled recordings support residual and
transfer checks only.

Fractional timing and coupled heights
-------------------------------------

:doc:`Compare two isolated doublets <gallery/inverse/continuous_doublets>`.
Use this optional readout only when independent controls establish a
Gaussian response with σ of **five samples**, a known pedestal and white
noise. Provide the measured noise RMS when possible. The readout corrects
an existing pair and keeps the original waveform and event count intact.

.. code-block:: python

   model = dp.models.Scientific(
       response="gaussian", sigma=2.5 * ureg.us,
       amplitude=150 * ureg.mV, noise_std=5.25 * ureg.mV,
   )
   # The acquisition rate must be 2 MHz for this width.
   result = model.deconvolve(trace)
   pairs = result.refine_doublets()
   keep = pairs.refined
   print(pairs.events.positions[keep], pairs.timing_radius[keep])  # samples
   print(pairs.events.amplitudes[keep], pairs.height_radius[keep])

A small network predicts continuous midpoint and separation using 43
samples centered on the proposed pair. Given the predicted times, the
two Gaussian columns define a linear least-squares problem for both
heights. The solve is differentiable during training. At inference we
average times from forward and reversed windows and solve for heights
on the measured samples. The event readout uses NumPy on the CPU.

The readout skips incomplete windows, gaps outside 2.5 to 13 samples,
nearby third detections within 30 samples of either outer event, and
noise outside 0.009 to 0.068 times the reference height. It also checks
the fitted residual, time changes and height range. Skipped entries
retain their original estimates with NaN radii. Inspect the mask before
using the estimates. Wide intervals flag ambiguous fits. They cannot
detect every shape error, false split or missed pulse.

What the error bars mean
^^^^^^^^^^^^^^^^^^^^^^^^^

Each pair has four half-widths, one for each time and height. On a
separate calibration split we divided each absolute error by its learned
scale and took the maximum across the four parameters. The finite-sample
90% quantile of those maxima gave a common multiplier of 2.572. The
calibration used 4,580 selected pairs from 4,608 independent synthetic
records. It targets simultaneous coverage for a selected pair drawn
from the same mixture. It does not imply 90% coverage at every gap.

On 9,216 new records, 9,151 pairs were selected and 91.0% of those
intervals contained all four parameters. Coverage ranged from 85.9%
to 94.5% across the 18 conditions. Timing mean absolute error on
records with exactly two detections fell from 0.286 to 0.259 samples.
Across all records, joint success increased from 71.6% to 75.1%.

**A wrong width invalidates the intervals.** In a separate check at
eight samples of separation and noise RMS 0.035, keeping the configured
width at five while changing the true width to 4.5 or 5.5 samples
reduced coverage to 17.4% and 14.8% respectively. At 5.5 samples joint
success fell from 20.1% to 7.2% after refinement. Use the adaptive
waveform model if the width is uncertain.

Resolution at a measured noise level
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

.. code-block:: python

   scores = result.doublet_resolution(gaps=[4, 6, 8, 10, 12], trials=128)
   print(scores)
   supported = scores.loc[scores.lower >= 0.90, "gap_samples"]
   print("Smallest supported gap in samples", supported.min())

The sweep generates fresh synthetic records using the measured or
provided noise ratio. It reports pointwise Wilson intervals. An empty
selection yields NaN. The sweep cannot validate the response shape or
the noise model of an experimental acquisition.

.. csv-table:: Joint recovery before and after refinement (%) on 512 new trials per cell
   :header: "Noise RMS", "4 samples", "6 samples", "8 samples", "10 samples", "12 samples", "8 samples, 4:1"

   0.015,45.3 → 48.2,90.8 → 93.6,100 → 100,100 → 100,100 → 100,78.5 → 84.2
   0.035,24.8 → 30.5,60.9 → 65.0,91.2 → 94.1,97.3 → 98.6,99.2 → 99.6,52.7 → 55.5
   0.060,23.2 → 30.7,40.0 → 49.8,69.9 → 77.0,88.9 → 93.4,95.7 → 97.5,30.5 → 35.0

This study uses new seeds and independent records per condition.
For each paired comparison both readouts see identical samples, including
cases with missing or extra events. The additional network trained on
4,608,000 synthetic doublets with continuously varying spacing, heights
and noise. Training uses MLX. Evaluation defaults to the bundled weights.

.. code-block:: bash

   python tools/train_doublet.py --output candidate.npz
   python tools/evaluate_doublet.py --output doublets.csv
   python tools/evaluate_doublet.py --width-check --output width-check.csv

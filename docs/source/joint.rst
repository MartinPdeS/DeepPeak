Synchronized pulse inference
============================

Choose the measurement first
----------------------------

* **Scientific** returns a direct neural waveform on long recordings.
  :doc:`Inspect a crowded trace <gallery/inverse/inspect_network>` with
  ``result.plot_inspection(interactive=True)`` on a graphical backend.
  Drag the sample range to compare input, waveform, timing score and residual.
* **Joint** is an experimental neural estimator for one isolated cluster
  of zero to four Gaussian events. It uses shared arrival times and
  independent heights across synchronized detectors.
* **Reference** fits the same physical model without neural proposals.
  It selects a count using BIC or accepts an independently known count.
* **Streaming** is the fixed-latency option for hardware deployment.
  The iterative offline estimators have variable runtime.

:doc:`Run the two-channel example <gallery/inverse/joint_channels>` to see
the physical decomposition, parameter correlations and event probabilities.

.. code-block:: python

   import DeepPeak as dp

   from TypedUnit import ureg

   model = dp.models.Joint(noise_std=3.5 * ureg.mV, amplitude=100 * ureg.mV, sigma=2.5 * ureg.us)
   result = model.deconvolve((scatter, fluorescence))
   print(result.arrival_times.to("us"))
   print(result.amplitudes[0].to("mV"))
   print(result.event_table(time_unit=ureg.us, signal_unit=ureg.mV))
   print(result.diagnostics)
   result.plot(channel=0, time_unit=ureg.us, signal_unit=ureg.mV)
   result.plot_precision()
   result.plot_uncertainty()
   result.report(path="cluster.html", time_unit=ureg.us, signal_unit=ureg.mV)

Use traces with the same sample rate, length and origin. Correct detector
delays before fitting. Supply baseline, reference amplitude and noise RMS
as compatible TypedUnit quantities for physical signals. A bare zero
baseline is allowed. Use a frequency quantity such as ``2 * ureg.MHz``
when supplying a sampling rate for a quantity trace. Numeric widths always
mean samples. Normalized simulations can still use plain numbers.

``result.deconvolved[i]`` carries channel i's signal units. The method
``result.uncertainties()`` returns timing and per-detector height bounds.
Pass ``calibration=calibration`` for calibrated half-widths. For different
detector dimensions give the table or report a tuple such as
``signal_unit=(ureg.mV, ureg.nA)``. The raw arrays, Fisher matrices,
bootstrap table and ``result.events`` use sample indices and storage units.
The HTML report embeds all figures and works offline.

Controls and assumptions
------------------------

Use independent isolated pulses, one per row. Keep entire acquisitions
separate between calibration, training and testing.

.. code-block:: python

   instrument = dp.Instrument.calibrate(signals=controls, sampling_rate=125 * ureg.MHz)
   instrument.plot()
   print(instrument.calibration.diagnostics)
   offline = dp.models.Scientific.from_instrument(instrument=instrument)
   cluster = dp.models.Joint.from_instrument(instrument=instrument)

Use measured ADC settings when available. Specify ``bit_depth`` and
``voltage_range`` for simulations. Calibration estimates response shape,
noise spectrum, pedestal drift and width variation. The joint likelihood
uses independent white noise and known Gaussian widths. Use the
:doc:`instrument-specific waveform network <instrument_model>` for asymmetric
responses. Large signed residuals, active bounds and solver failures merit
review. The review flag uses a heuristic threshold of 1.5 times the noise RMS.
The report also flags four or more adjacent identical maxima above five
noise SDs, or a lag-one residual correlation exceeding 4 / √N in magnitude
when residual RMS exceeds a tenth of nominal noise. Quantization can also
produce a plateau. These screens do not recover clipped data or establish
correct separation.

Center the cluster midpoint within 0.6 σ of the middle sample. Supply at
least 6.4 σ of context on each side. Joint assumes common σ ≥ 4.75 samples.
It interpolates the proposal input to 65 samples at σ = 5, then fits the
original measurements. Interpolation changes noise correlations. Recheck
count calibration when changing sampling, channel balance or width. The
network uses the mean of the reference-normalized channels and expects
effective RMS from 0.009 to 0.068. Reference allows separate widths.

What the network learns
-----------------------

The bundled joint.npz checkpoint uses 16 projected waveform features and
one noise feature. Three hidden layers predict count logits and conditional
location and height proposals. Training combines count cross-entropy, robust
parameter loss and Gaussian reconstruction. The generator includes blanks,
singles, weak neighbors and close clusters. Each update after the first
replays 32 difficult examples in a batch of 256. Training used 9,500 updates
with seed 81471. A separate 8,192-window split with seed 81472 sets the
softmax temperature.

``proposal`` contains the neural times and pooled normalized heights for
the proposed count. The continuous fit initializes channel heights by
nonnegative least squares and uses multiple timing starts. The estimate
minimizes squared residuals in noise units among the starts tried.
``output`` renders the fitted events at 0.26 σ. Use Scientific to see a
direct neural sample sequence.

``check_count=True`` compares the neural count, runner-up and one lower
count by BIC minus twice the network log probability. This heuristic can
help isolated pairs but merged many larger clusters in testing. It is
disabled by default. Supply ``count=2`` only when known independently.

Precision and uncertainty
-------------------------

With the full noise-weighted measurement Jacobian J, information is
JᵀJ. The parameter order is shared times followed by all heights of
channel one, then channel two and so on. ``fisher_information``,
``covariance``, ``correlation`` and ``cramer_rao`` describe the fitted
point. ``identifiability`` is the condition number after normalizing the
Jacobian columns. Large values indicate strong coupling. Singular fits
report unavailable covariance. The Cramér–Rao comparison assumes fixed
count and locally unbiased estimation away from boundaries. The inverse
information gives a local reference. It does not estimate a posterior.

To sample the joint variability of the estimator, call
``draws = result.bootstrap(trials=256, seed=70581)``. Each replica adds
independent Gaussian noise to the reconstructed measurements and reruns
inference with the original count policy. Inspect ``draws["count"]`` before
using ``result.plot_tradeoff(draws=draws)`` on a doublet. The scatter plot
retains two-event fits and compares them with a linearized Gaussian ellipse.
The bootstrap assumes the fitted physical model is correct.

For simultaneous intervals, build triples of results, true times and
true heights shaped (channels, count) from independent correct-count
calibration windows. Use the same acquisition distribution, model,
channel order and count at evaluation.

.. code-block:: python

   calibration = dp.IntervalCalibration.fit(records=records, coverage=0.95)
   radii = calibration.radii(result=result)
   result.plot_uncertainty(calibration=calibration)

The calibration score is the largest absolute parameter error divided by
its local SD reference. The order statistic at ceil((n + 1) × coverage)
sets the multiplier. This measures joint coverage conditional on correct
count under exchangeability. Always report missed and extra events separately.

Validation
----------

.. figure:: benchmarks/joint-recovery.svg
   :alt: Recovery across four separations and two height ratios.

   Each point uses 256 fresh noise realizations. Success requires exactly
   two events, both times within two samples and both first-channel heights
   within 10%. The second detector has heights 0.30 and 1.00. All methods
   see identical first-channel samples. Shading gives pointwise 95%
   Wilson intervals. The second detector supplies additional information.

.. figure:: benchmarks/joint-counts.svg
   :alt: Event count confusion matrix on 1280 synthetic windows.

   Each row contains 256 test windows. The neural count was correct in 90%
   overall. Triplets were hardest. The mean multiclass Brier score was 0.142.
   On 233 correctly counted doublets, 229 intervals covered all four
   parameters after calibration on 234 independent correct-count pairs.
   These results apply to the stated simulation distribution only.

Width matters. With gap eight, heights 1 and 0.7, assumed σ of five
and actual σ of 5.25, the two-channel model recovered only 77 of 256
pairs. Do not extrapolate matched-width precision to a drifting instrument.

Reproduction
------------

Run from the checkout with DeepPeak installed. Only retraining the joint
network requires the optional Apple MLX backend. Keep the bundled checkpoint
for reproducing the plots.

.. code-block:: bash

   python tools/train_joint.py --output candidate.npz
   python tools/validate_joint.py --trials 256
   python tools/benchmark_joint.py --trials 256 --seed 895346
   python tools/plot_joint.py
   python tools/stress_joint.py

Use ``--check-count`` on both validation commands to audit the alternative.
The CSV files include count selection, matched precision and recall, joint
recovery, wall time per window and conditional parameter errors. The
reference is Gaussian maximum likelihood for a specified count with BIC
for selection. Sparse and the refined Scientific model are additional
one-channel baselines.

For fixed-rate hardware, use ``dp.models.WaveformV4.train(dataset=train,
profile="nano", scientific_teacher=True)``. This distills the Scientific
Gaussian waveform into the first student output during quantization-aware
training. Other outputs keep their original teachers. Check held-out
errors before exporting with ``student.to_fpga().export(directory="rtl")``.

Stress checks and deployment
----------------------------

On 128 paired synthetic windows with an eight-sample gap, height ratio
0.7 and noise SD 0.035, the default single-channel estimator recovered
108 controls. Increasing the actual width by 5% reduced this to 25.
Supplying the corrected width recovered 96 of those same wider pairs.
None of the wider cases triggered the residual screen. Check the
instrument width independently. Clipping at one reference amplitude
prevented recovery in all 128 windows and flagged all 128 for review.
Moving-average noise at unchanged RMS reduced recovery to 86 windows.
These are exploratory stress cases. Labels from independent instruments
are needed for experimental performance claims.

Run the optional TensorFlow comparison on a synthetic instrument with

.. code-block:: bash

   python tools/distill_joint_study.py --output student-rtl

This trains two short Nano runs on matching synthetic windows and exports
the Scientific-distilled student. It does not replace the distributed
streaming weights. Validate the generated testbench and synthesize for
your device before selecting a clock.

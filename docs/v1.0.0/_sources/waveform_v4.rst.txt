From instrument calibration to FPGA inference
=============================================

:doc:`Compare the literal V3 and V4 outputs <gallery/inverse/waveform_v4>`
on the same 200 µs record. V4 adds a local width estimate and reduces the
number of nonzero products. For accurately calibrated close pairs, start
with V3 Precision. For smaller hardware budgets, benchmark V4 on the
target instrument.

Calibrate with reference pulses
-------------------------------

Use an independent recording of isolated positive pulses. Select the time
and voltage columns explicitly for multichannel files. Inspect the width
distribution and noise spectrum before proceeding.

.. code-block:: python

   import DeepPeak as dp

   controls = dp.Trace.from_csv("controls.csv", time_unit="s", signal_unit="V")
   instrument = dp.Instrument.from_trace(trace=controls)
   instrument.plot()
   trace = dp.Trace.from_csv("measurement.csv", time_unit="s", signal_unit="V")
   model = dp.Model.pretrained(name="precision", instrument=instrument)
   result = model.deconvolve(trace)
   result.plot_deconvolution()
   result.plot_events()
   result.plot_residuals()
   result.plot_uncertainty()

The names **nano**, **standard** and **precision** select V4. Use
**v3-precision** for the larger V3 reference. All three sharpening targets
and the amplitude and error outputs retain their :doc:`V3 interpretation
<waveform_v3>`. The sixth output, **result.local_width**, estimates σ in
samples near arrivals. Its raw FPGA code is 4096 times the ratio of
estimated to configured width. Do not interpret it in empty regions.
The nominal forward check still assumes a common Gaussian width.

Simulate and train
------------------

:doc:`Generate instrument windows <gallery/generation/replay_instrument>`
using paired draws of measured height and width, median aligned response,
independently sampled pedestal endpoints and the estimated noise spectrum.
Short baseline segments limit low-frequency resolution. Supply known ADC
range, bit depth, missing codes and electronics explicitly. An unlabelled
recording alone cannot identify them reliably. Applying extra bandwidth
or noise to an empirical response can double-count instrument effects.

.. code-block:: python

   dataset = instrument.simulate(n_signals=4096, overlap_probability=0.8, seed=42)
   training, validation, test = dataset.split(seed=321)
   student = dp.models.WaveformV4.train(dataset=training, profile="standard", steps=1000)
   student.deconvolve(validation[0]).plot()

Install **DeepPeak[ml]** for training. Use the validation split to choose
settings, then evaluate once on the held-out split. Each synthetic window
is its own acquisition. They share calibration. Split experimental data
by acquisition before windowing or calibration. Keep independent labels
for experimental accuracy claims.

To stress the readout, specify **event_count=2**, **ratio=0.01** and
**separation=8** for a 100:1 pair eight samples apart. Ratios relative
to the first pulse and controlled gaps apply to doublets. Up to 30 events
can be simulated per window. Available shapes include empirical, Gaussian,
Lorentzian, Voigt and asymmetric. Width parameters for non-Gaussian
profiles scale their argument. A Lorentzian has no finite standard
deviation. Noise options include measured, white, pink, correlated,
signal-dependent Poisson and impulsive. The overlap probability controls
the close-pair draw. Random arrivals may also overlap.

Benchmark against independent methods
--------------------------------------

.. code-block:: python

   report = dp.Benchmark(
       instrument=instrument,
       models=["v3-precision", "precision", "sparse", "wiener", "fit"],
       trials=128,
       seed=9042,
   ).run()
   report.plot_resolution()
   report.plot_dynamic_range()
   report.plot_information()

The :doc:`instrument study <gallery/analysis/instrument_resolution>`
varies separation, noise, height ratio and true width one at a time.
Trials per condition are paired across models. Larger trial counts
increase run time, particularly for iterative fits. The nonlinear fit is
given the true count of two and tries two initial separations. Sparse
recovery estimates the count. Both render fitted heights at 0.26σ for
waveform comparison. The Wiener reference uses a regularized Gaussian
frequency response. The information curve is a local Cramér–Rao bound
for the first arrival under a Gaussian, white-noise reference with known
count, common width and unknown pedestal. Empirical waveforms, biased
estimators and matched-only errors need not obey that reference curve.

Choose a fixed-latency core
---------------------------

.. code-block:: python

   from TypedUnit import ureg

   limits = dp.fpga.Constraints(clock_frequency=125 * ureg.MHz, max_latency=80, max_multipliers=300)
   study = dp.Optimizer(calibration=instrument.calibration, constraints=limits).run()
   core = study.best_model.to_fpga()
   print(core.report())
   core.verify()
   print(core.synthesize())
   core.export(directory="rtl")

The optimizer screens both generations using synthetic Gaussian doublets.
Direct export accepts **max_latency** and **max_multipliers** as hard
checks on the chosen profile. Verification runs Verilator with a C++20
compiler. Generic Yosys synthesis reports pre-mapping cells. A vendor
toolchain and target part are needed for actual DSP use and timing.

At σ of five samples, V4 Nano, Standard and Precision require 64, 256
and 768 nonzero products and 30, 59 and 65 clocks respectively.
The registered peak reader adds 15 clocks. All six outputs advance
together. The requested clock frequency sets constraints only.

Accuracy and reproducibility
-----------------------------

See :doc:`waveform_cards` for success intervals. At eight samples with
correct calibration, Precision drops from 87.5% for V3 to 75.0% for V4.
On 4:1 pairs it rises from 4.1% to 12.3%. At four samples V4 Precision
reaches just 3.3%. Avoid using a successful reconstruction alone as proof
of correct timing or event count.

Run **python tools/train_v4.py --profile precision** for all three width
banks. Repeat for standard and nano. The synthetic training batches use
zero to three positive Gaussian pulses, deliberately miscalibrated widths,
weak neighbours and white noise. The residual kernels fold identity taps
into dilated convolutions before quantization. Training uses the V3
Precision teacher at each bank's reference width, supervised targets and
a Gaussian reconvolution penalty. Custom training replays hard windows.
The broader simulator options are available for custom training only.
Use **python tools/compare_compression.py** to screen post-training
arithmetic and structural changes. Require fresh validation after pruning.
Run **python tools/evaluate_v3.py --check** to verify the full leaderboard
and generated cards before release.

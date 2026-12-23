Resolving close pulses with WaveformV2
========================================

:class:`DeepPeak.models.WaveformV2` returns the direct voltage estimate
at each sample. Its target preserves isolated peak height and reduces
the Gaussian standard deviation to 26% of the input value. The original
:doc:`Standard model <conditioned>` targets 30%. Compare the two on
:doc:`a 200 µs record <gallery/inverse/waveform_v2>`.

.. warning::

   Both models need a calibrated input width between four and six samples.
   A single broad pulse can split into several estimated events when the
   configured width is too small. Determine the width from
   :doc:`independent isolated controls <gallery/inverse/calibrated>` before
   using this model on a new acquisition.

.. code-block:: python

   import DeepPeak as dp
   from TypedUnit import ureg

   model = dp.models.WaveformV2(sigma=2.5 * ureg.us, amplitude=150 * ureg.mV)
   result = model.deconvolve(trace)  # trace sampled at 2 MHz
   voltage = result.deconvolved.m_as("mV")
   result.plot(show_uncertainty=True)
   events = result.detect(threshold=30 * ureg.mV)

Reading a maximum
-----------------

For strict local maxima on waveform results, the default event readout now
fits a parabola through the left, center and right samples. This changes
reported positions and heights without changing the waveform. Use
``result.detect(interpolate=False)`` for the center sample. Threshold and
prominence tests precede interpolation. Flat tops keep their sampled
position. Interpolation cannot recover a second pulse when the waveform
has one maximum.

For a target ratio r, the forward check smooths with a Gaussian of width
σ√(1 − r²) and applies gain 1/r. A low residual does not establish correct
event count. Timing errors and overlapping neighbours can bias both
height estimates. The offline V2 error band has its own weights. In the
separate fixed-ratio sweep its nominal 90% band covered 87.2–95.3% of
active samples across conditions.

Held-out resolution study
-------------------------

Each row used 512 independent 128-sample doublets with the same noise and
arrival times for all methods. Input σ was five samples, heights were
independently uniform from 0.45 to 1.3 reference units, and white Gaussian
noise had RMS 0.035. The midpoint was continuous and uniform from sample
55 to 73. A joint success requires exactly two events, one-to-one matching
within two samples, and both heights within 10%. The first column of
results uses the released Standard readout. The next two use the same
quadratic interpolation. The last fit gets the true count and width and
uses three initial separations. It does not get the true positions.

.. list-table:: Successful pairs out of 512
   :header-rows: 1

   * - Gap (samples)
     - Standard sampled
     - Standard interpolated
     - V2 interpolated
     - Known-count fit
   * - 4
     - 26
     - 26
     - 71
     - 99
   * - 6
     - 230
     - 260
     - 292
     - 314
   * - 8
     - 397
     - 420
     - 426
     - 479
   * - 10
     - 472
     - 483
     - 492
     - 511
   * - 14
     - 504
     - 506
     - 506
     - 512

At gap four, V2 met the timing criterion for 158 pairs. Only 71 also
met the height criterion. The improvement over interpolated Standard
was 8.8 percentage points (paired 95% bootstrap interval 6.3 to 11.5).
At gap eight the interval includes zero. Both CNNs rejected all 512
blanks. V2 succeeded on 504 isolated pulses versus 509 for Standard.
Use :doc:`the information example <gallery/analysis/doublet_information>`
to examine why the individual amplitudes are poorly determined.

The :download:`test table <benchmarks/v2-test.csv>` includes exact
synthetic targets passed through the same readout. A perfect 0.30σ
target yielded only 9 successes at gap four, compared with 208 at 0.26σ.
These figures describe the representation and detector together. They
are not ceilings on distorted network output. Compare event metrics
across ratios. Waveform RMSE uses each network's own target.
For gaps −1 and 0 the records contain blanks and singles respectively.
The gain columns give paired differences in success proportions against
interpolated Standard from 2,000 trace resamples. Intervals exclude model
selection and retraining variability.

Failure cases
-------------

:download:`Stress tests <benchmarks/v2-robustness.csv>` use 256 records per
case and an eight-sample gap. With true σ = 4 and configured σ = 5, V2
succeeded on zero pairs. Giving it the true width raised that to 231.
At σ = 6 the corresponding counts were 10 and 154. For unequal heights
1.25 and 0.25, only one pair met the joint criterion. Do not rely on V2
for very weak neighbours or clipped signals without independent controls.

The two unlabelled recordings are from one run. V2 produced 36 and 121
local maxima after the same transfer preprocessing as Standard. The
first trace exceeded the training height range. No experimental recovery
accuracy is claimed. See :doc:`study_plan` for independent validation.

Training and model selection
-----------------------------

The :download:`validation sweep <benchmarks/v2-validation.csv>` used
128 trials in each of nine conditions, seed 274412. The final model was
selected by total joint successes before running the separate test
seed 835119. V2 scored 866/1152 against 848/1152 for Standard.
The four-stage teacher scored 684/1152. We kept the better
height-trained ten-channel student as the deployable model.

The teacher starts from a fixed Standard prediction. Each stage applies
the transposed Gaussian blur to the measurement residual, takes a fixed
0.025 gradient step and adds a learned dilated convolutional correction.
The 254,186 trainable parameters include an auxiliary head. Every seventh
batch includes wider shape variation, widths three to twelve samples,
blanks through ten events, asymmetric tails, clipping, drift and
correlated noise. The teacher and distilled students are research
experiments. Neither the teacher nor its expanded width range is used
for V2 inference.

The student starts from frozen Standard weights copied into trainable
variables. Quantization-aware training uses batches of 32 records,
seed 56219, continuous σ from four to six, heights 0.35 to 1.33
and noise RMS 0.035. Its loss combines waveform and slope errors,
forward consistency, relative height, Huber, negative regions, valleys,
a cumulative transport penalty and robust peak error after interpolation.
Training-only heads predict centers, height, fractional offsets,
multiplicity and sample error. Hardware only needs the waveform output.
To reproduce the selected run in a source checkout with the ML extra:

.. code-block:: bash

   python tools/train_student.py --mode height --ratio .26 --steps 7500 --calibrated --output calibrated-0.26.npz
   python tools/evaluate_v2.py --test --trials 512 --output test.csv
   python tools/v2_robustness.py

The test command reads the bundled model. For custom deployment, use
``dp.fpga.Pipeline(model="v2", weights="calibrated-0.26.npz")``.
The optional scripts ``tools/train_diagnostics.py --v2`` and
``tools/train_noise.py --v2`` refit the auxiliary archives using the
bundled V2 weights. For the teacher, objective ablations and distillation
runs see ``tools/run_v2_study.sh``.

Fixed-latency readout
---------------------

.. code-block:: python

   core = model.to_fpga(sampling_rate=2 * ureg.MHz)
   print(core.report())
   core.export(directory="v2_rtl")

The signed 16-bit V2 core emits one waveform sample per clock after
66 clocks. The optional ``peak_interpolator.sv`` accepts valid nonnegative
waveform codes and indices. Its pipelined 12-bit divider adds 14 clocks
from the captured center sample. It uses three consecutive valid samples,
a strict maximum and a default minimum height of 819 counts. It does
not implement offline prominence or plateau handling. Read the
integer center index, signed Q12 offset and unsigned rounded height
only on ``peak_valid``. Use :func:`DeepPeak.fpga.interpolate` to simulate
the readout alone. The fixed-width ``deeppeak_peaks.sv`` top connects
both stages on one clock. Its delay is 81 clocks from ADC to peak word,
including one clock at the interface. Use ``core.run_peaks(adc=codes)``
to simulate the complete path and ``core.report()["peak_latency"]``
to check the delay after pruning. At 125 MHz, 66 clocks would be
528 ns and 81 clocks would be 648 ns.

.. code-block:: bash

   verilator --binary --timing -CFLAGS -std=c++20 --top-module tb_interpolator peak_interpolator.sv tb_interpolator.sv
   ./obj_dir/Vtb_interpolator
   verilator --binary --timing -CFLAGS -std=c++20 --top-module tb_interpolator -DCHAIN deeppeak.sv peak_interpolator.sv deeppeak_peaks.sv tb_interpolator.sv
   ./obj_dir/Vtb_interpolator

Generic synthesis at σ = 5.625 and zero pedestal counted 949
multiplications in the fixed waveform core and one in the interpolator.
The 125 MHz clock constraint is a target. Board timing and physical
resource usage need a vendor implementation.

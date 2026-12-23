Waveform deconvolution from calibration to FPGA
===============================================

For narrower targets and sub-sample event readout see :doc:`waveform_v2`.

Start with :class:`DeepPeak.models.Waveform` for positive, baseline-corrected
Gaussian pulses with a common standard deviation of four to six samples.
Use :doc:`gallery/inverse/conditioned` to see the raw CNN outputs.
For wider responses use the :doc:`offline resampling path <waveform>`.

.. figure:: ../images/conditioned.svg
   :alt: Three networks resolve a triplet but miss a two-microsecond doublet.

   At 155–157 µs each network merges two pulses. A small forward residual
   tells you that the estimate can explain the measurement. Different
   pulse combinations can explain the same noisy data.

Getting started
---------------

.. literalinclude:: ../snippets/waveform.py
   :language: python

Each output sample represents voltage above the pedestal. For an isolated
Gaussian of height A and width σ, the training target has height A and
width 0.3σ. Targets add. This convention changes integrated charge.
The original unbroadened source is not uniquely determined by the input.
Avoid interpreting the first or last 23 samples because of zero padding.

Neural deconvolution
--------------------

Use ``result.deconvolved`` for the direct waveform. Only ``result.events``
or ``result.detect(threshold=30 * ureg.mV)`` selects local maxima.
Minimum height defaults to 20% of the reference. Prominence defaults to
half the estimated input noise RMS, capped at the minimum height.
Strict maxima are refined with three-point interpolation. For discrete
sample values use ``result.detect(interpolate=False)``.
The ``Sparse`` comparison renders fitted events at the target width.
Check agreement across approaches on your own traces.

.. code-block:: python

   models = [
       network(sigma=5, amplitude=150 * ureg.mV)
       for network in (dp.models.WaveformTiny, dp.models.Waveform,
                       dp.models.WaveformXL, dp.models.Sparse)
   ]
   comparison = dp.compare(trace=trace, models=models)
   comparison.plot()

``result.reconvolved`` restores the pedestal after smoothing with width
σ√0.91 and gain 1/0.3. The residual is measured minus reconvolved.
A learned offline head uses 13 input and output samples, width and model
identity to estimate the conditional 90th percentile of absolute sample
error. The head also scores whether a pulse within σ belongs to a pair
closer than 1.3σ. ``confidence`` is one minus that ambiguity score.
Neither score is a calibrated probability. The band concerns sample
values, not fitted event heights. Allow 29 samples for head context.

Experimental signals
---------------------

Use :doc:`gallery/inverse/calibrated` with isolated references from
a separate recording at the same acquisition settings. The fitted
median width, median pedestal and 90th percentile height set the model
configuration. Check width variation, asymmetry, baseline and the noise
spectrum in ``calibration.plot()``. The outer 10% at each end of a control
must contain baseline. Observed voltage extrema cannot tell you the ADC
rails. Use the instrument specification for those.

Training heights span 0.36 to 1.32 times the reference. The diagnostic
``exceeds_training_height`` flags high output samples. Overlaps can also
trigger this flag. Correct drift before inference. The hardware expects
one reference height to span 4096 ADC counts above a fixed pedestal.

For measured white noise set ``noise_std=6 * ureg.mV`` on a model, or
use ``from_calibration(calibration=calibration, use_noise=True)``.
This optional setting must be 0.002–0.07 of the reference. The bias
adjustments are fixed during export, with no change in streaming delay.
The unknown-noise default uses the original coefficients. Use
``tools/train_noise.py`` to refit slopes on synthetic records (seed 942219,
3,000 batches per model). On independent simulations with 7% noise,
Standard RMSE improved from 0.0517 to 0.0496. With 0.5% noise the same
option increased error from 0.0206 to 0.0215. Check on independent
controls before enabling it. The error head was trained without this
option. Run ``python tools/validate_noise.py`` to reproduce the comparison.

Simulation
----------

:doc:`gallery/generation/electronics` combines physical units, sub-sample
Poisson arrivals, a causal ringing response, independent white noise,
pink noise, drift and ADC limits. Set ``pulse`` to Gaussian, Lorentzian,
Asymmetric, ExGaussian or Measured from ``dp.pulses``. Set amplitude and
width distributions with ``dp.distributions``. Gaussian support is truncated
at seven widths and other analytic shapes at 64 widths. Events outside
the recording are omitted. Use non-Gaussian shapes to measure domain
shift. The bundled networks were trained on Gaussians.

Training
--------

Install the ML extra in a source checkout. These commands create new
archives in the working directory. Standard starts from the original
packaged waveform weights. Tiny uses XL as its teacher.

.. code-block:: bash

   python tools/train_waveform.py --conditioned --channels 10 --steps 10000 --output standard.npz
   python tools/train_waveform.py --conditioned --channels 16 --steps 14000 --output xl.npz
   python tools/train_waveform.py --conditioned --channels 5 --steps 12000 --teacher xl.npz --output tiny.npz

Training uses seed 7341 and batches of 64 synthetic windows. The Gaussian
width is drawn uniformly from four to six samples with additional ±0.1
variation. Every third batch concentrates on 3.5–10 sample gaps. The
:doc:`original objective <waveform>` uses the width of the current batch.
Tiny adds 0.4 times the mean squared deviation from XL. Quantization uses
straight-through gradients. A learned per-channel slope adjusts the
bias by the difference between configured sigma and five.

Try ``--mine --residual`` to emphasize the hardest quarter of each batch
and initialize middle layers with identity shortcuts folded into the
kernel. On 512 new validation doublets per width (seed 433138), this
Tiny variant increased RMSE at all five tested widths. At σ = 5, RMSE
rose from 0.0325 to 0.0354 reference units. The bundled Tiny uses the
original training settings. Reproduce with
``python tools/validate_candidate.py candidate.npz`` after training the
variant. For a measured response supply ``--response pulse.npy`` with a
baseline-subtracted, single-pulse shape sampled at σ = 5. This disables
the Gaussian consistency loss. Check the custom network using
``dp.fpga.Pipeline(model="standard", weights="standard.npz", sigma=5)``.
Revalidate its forward model and uncertainty separately.

The optional script ``tools/train_diagnostics.py`` trains the diagnostic
head on separate simulated records (seed 86524) using the installed
model archives in the checkout. It writes the packaged diagnostic weights.

FPGA deployment
---------------

.. code-block:: python

   core = model.to_fpga(sampling_rate=2 * ureg.MHz, clock_frequency=125 * ureg.MHz)
   print(core.report())
   core.export(directory="waveform_rtl")

.. list-table:: Generic structural results before FPGA technology mapping
   :header-rows: 1

   * - Network
     - Channels
     - Delay (clocks)
     - Nominal ns at 125 MHz
     - Multiplications
   * - Tiny
     - 5
     - 61
     - 488
     - 337
   * - Standard
     - 10
     - 66
     - 528
     - 931
   * - XL
     - 16
     - 71
     - 568
     - 1972

Counts use Yosys on the fixed core at a pedestal of −317 and sigma 5.75.
Run the following inside an export directory.

.. code-block:: bash

   yosys -p 'read_verilog -sv deeppeak.sv; hierarchy -check -top deeppeak; proc; opt; wreduce; opt; check -assert; stat'
   verilator --binary --timing -CFLAGS -std=c++20 --top-module tb_axis deeppeak_axis.sv tb_axis.sv
   ./obj_dir/Vtb_axis

Use ``deeppeak.sv`` for a fixed width or ``deeppeak_axis.sv`` for a
continuous AXI4-Stream interface with an always-ready receiver and no
backpressure. Set signed ``width_delta_q8`` to round(256 × (σ − 5)) in
[−256, 256]. Hold it stable during synchronous active-low reset before
sending samples. Invalid ticks advance time and inject padding. See
:doc:`fpga` for drain timing. Both cores accept one sample per clock.
The diagnostic head and event extraction are offline.

Use :doc:`gallery/fpga/waveform_precision` to explore coefficient
rounding and pruning on independent calibration streams.
Use ``model.to_fpga(drop_channels=1)`` to remove one complete channel
per hidden layer, ranked by incoming and outgoing weight norms. Weight storage
is signed eight-bit Q6 even when fewer effective bits are used.
Recheck the chosen latency, held-out accuracy and resource report after
pruning. Operations do not directly predict DSP count. Physical timing,
power, and resource utilization need a specific FPGA and place-and-route.

Scientific validation
---------------------

On the :doc:`same 100 pairs per condition <waveform>` eight samples apart,
With sampled maxima, Standard recovered both times and heights in 67, 76 and 48 trials at
σ = 4, 5 and 6. The original fixed core achieved 0, 78 and 4. With
offline resampling the original model reached 81 and 66 at σ = 4 and 6.
Use measured widths. These results do not imply robustness to an
unknown or incorrect calibration.

The separate paired sweep below uses 100 trials per cell, seed 583215,
height ratio 0.7, larger height uniform from 0.65 to 1.3, random pulse
order and additive Gaussian noise of RMS 0.035 reference units. All
methods receive the true width. The scoring rule requires exactly two
maxima, both within two samples and 10% height of the injected events.
All models use the same interpolated peak readout, including the rendered
Sparse waveform. V2 uses a 0.26σ target. The remaining rows use 0.3σ.

.. list-table:: Joint successes out of 100 at σ = 5 samples
   :header-rows: 1

   * - Gap (samples)
     - Tiny
     - Standard
     - V2
     - XL
     - Sparse
   * - 4
     - 0
     - 0
     - 2
     - 1
     - 0
   * - 6
     - 43
     - 51
     - 45
     - 51
     - 0
   * - 8
     - 57
     - 73
     - 74
     - 64
     - 86
   * - 10
     - 59
     - 95
     - 95
     - 93
     - 100
   * - 14
     - 98
     - 99
     - 100
     - 100
     - 100

Run ``python tools/benchmark_conditioned.py`` for the
:download:`full sweep <benchmarks/conditioned.csv>`. Relative waveform
error is the square root of total squared error divided by target energy.
Timing and height errors include matches only. Misses and extras are
means per trace. Coverage is averaged over trials for samples where
the target exceeds 0.1 reference units. Across the 15 cells the
nominal 90% band covered 86.9–97.5% for Standard and as little as
74.6% for Tiny. See :doc:`gallery/analysis/resolution_map` for a smaller
executable study.

Transfer and blind evaluation
-----------------------------

``tools/transfer_waveforms.py`` reads the first 500,000 samples in each
of two unlabelled recordings from one run. The first file supplies a
rough FWHM-based scale and a reference height of 0.182 V. Decimation by
seven with antialias filtering puts sigma near 4.74 samples. Standard
produced 36 and 120 local maxima. The first file reached 3.75 times
the reference, outside the training range. These descriptive counts
cannot measure precision, recall or generalization.

For a blind study, hold out whole acquisition IDs before windowing.
Collect isolated pulses, blanks and controlled doublets at known delays
and height ratios across independent sessions. Record sample rate,
gain, ADC rails, trigger timing, channel, instrument settings and run ID.
Freeze model weights, calibration and detection thresholds before
opening the test labels. Store independent timing and voltage references
as ``Dataset.events``. Compare with ``dp.Benchmark(detectors={"cnn": model},
dataset=test, tolerance=1 * ureg.us).run()``. Report acquisition-level
intervals and failure examples. See :doc:`study_plan` for the protocol.

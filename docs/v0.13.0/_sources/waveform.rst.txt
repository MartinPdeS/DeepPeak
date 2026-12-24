Waveform deconvolution
======================

This page covers the original fixed-width CNN. See :doc:`conditioned`
for the three networks with configurable width.

Use :func:`DeepPeak.deconvolve_waveform` when you need one sharpened
amplitude per input sample. The experimental CNN runs with the base
DeepPeak installation. Its single output channel is the waveform itself.
See :doc:`gallery/inverse/waveform` for the full 200 µs example.

.. literalinclude:: ../examples/inverse/waveform.py
   :language: python
   :start-at: import numpy
   :end-at: output_mv =

How to read the output
-----------------------

Use positive, baseline-corrected Gaussian pulses. Measure their common
standard deviation on separate isolated references and supply a fixed
reference height in the same units as the recording. The input gain maps
this height to 4096 ADC counts. Training heights span 0.36 to 1.32 times
the reference. Validate gain, width and noise on your instrument.

For an isolated input pulse of height A and width σ the training target
has height A and width 0.3σ at the same center. Targets add when pulses
overlap. The integral is therefore smaller than the input integral.
A local maximum can also fall between samples. These effects matter if
you estimate pulse heights or integrate charge downstream.

The native input sigma is five samples. The offline function accepts
three to forty samples and uses cubic interpolation for other widths,
with Gaussian smoothing before downsampling. It maps the output back
to the original grid and clips negative interpolation excursions to zero.
Use the central portion of each capture. Zero padding affects 23 samples
on either side at the native scale. Information lost to noise, clipping
or nearly coincident pulses cannot reliably be recovered.

Fixed-rate hardware
-------------------

.. code-block:: python

   import DeepPeak as dp

   core = dp.fpga.Pipeline(model="waveform", baseline=0)
   print(core.resources)
   core.export(directory="waveform_rtl")

The six convolution layers use 1,631 parameters and dilations 1, 2, 4,
5, 2 and 1. Each output sees 47 samples. The core accepts one signed
16-bit ADC sample per clock and emits a nonnegative signed 16-bit
``waveform`` value in counts above the configured pedestal. Read it
alongside ``sample_index`` on ``out_valid``. There is no peak threshold,
spacing setting or FIFO. The reset, gap and drain conventions and core
testbench commands are the same as in :doc:`fpga`.

The bundled network delays each sample by 66 clocks including 23 clocks
of lookahead. This would be 528 ns at 125 MHz. Timing and resource fit
require a specific part and place-and-route. The RTL requires the native
five-sample width. Offline interpolation is outside this timing budget.

Training and verification
-------------------------

Run ``python tools/train_waveform.py --output trained.npz`` with the ML
extra installed. Supply the archive to ``Pipeline(model="waveform",
weights="trained.npz")`` to test or export a new network.

Training used seed 7341 and 12,000 batches of 64 synthetic windows of
80 samples. Inputs include blanks, singles, doublets and triplets,
sigma 4.9 to 5.1 samples, random sub-sample shifts, constant offsets
and Gaussian noise. Quantization-aware training uses straight-through
gradients for rounded 8-bit weights and 16-bit activations.

The objective adds four mean squared errors. It uses sample errors,
errors masked at target maxima (weight 1.5), first-difference errors
(weight 0.5) and agreement with the clean input after reconvolution
(weight 0.45). The nominal reconvolution Gaussian has variance
5² − 1.5² and gain 5 / 1.5 to restore isolated heights. The last term
uses the central 40 samples to avoid padding effects.

Held-out synthetic results
--------------------------

Run ``python tools/benchmark_waveform.py`` to reproduce the table.
Each condition uses 100 independent 128-sample traces (seed 43315),
heights uniform from 0.45 to 1.3 reference units and Gaussian noise
of standard deviation 0.035 units. Gaps and sigma are in samples.
All methods receive the same input within each trial. The input baseline
uses the unprocessed signal. The three event models use direct inference
without refinement. For their waveform RMSE only, each estimated event
is rendered at the target width. The CNN is scored directly against the
target, in reference amplitude units.

A timing success requires exactly the true count, with one-to-one
matching within two samples. Joint success also requires every height
within 10%. Extra events are unmatched predictions across all trials.
For the input and all waveform rows, the evaluation reads sample maxima
with minimum height and prominence of 0.2 reference units. The detector
is external to the network. The calibrated rows supply the true input
width to the offline CNN. Tiny, Standard and XL receive that same width
through a register. Other rows assume five samples.

At eight samples of separation and nominal width, 78 of 100 pairs
met both tolerances. At four samples only six did. The waveform can
have low average error while merging a close doublet. These simulations
do not establish accuracy on experimental recordings.

.. csv-table:: Waveform error and pair recovery
   :file: benchmarks/waveform.csv
   :header-rows: 1

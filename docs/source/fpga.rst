Fixed-latency FPGA pulse detection
===================================

For a sharpened sample stream, see :doc:`waveform`. The following
sections cover the default event model.

Use this core for positive Gaussian pulses on a continuous signed 16-bit ADC
stream. Two learned convolution steps use the residual from a fixed Gaussian
response, followed by two 12-channel convolutions and five output channels.
Every input takes the same path, even when peaks overlap. There is no
iterative fitting, frame normalization or runtime width search.

Choose the tap spacing
----------------------

Measure the typical Gaussian standard deviation in ADC ticks on isolated
pulses. Divide FWHM by 2.355 to obtain this width. Select one spacing before
export. It sets the distance between convolution taps while retaining one
input per clock. The training range was approximately 3.5 to 5.7 times
that spacing. Very small spacings have limited validation.

.. csv-table::
   :header: "Spacing","Suggested sigma","Lookahead","Core delay","At 125 MHz"

   6 (default),21 to 30 ticks,82 ticks,124 clocks,992 ns
   7,around 34 ticks,95 ticks,137 clocks,1.096 µs

The 125 MHz clock is a design target. Device utilization and timing require
synthesis, placement and routing for the selected part. The delay starts at
capture of the indexed sample and ends at the registered core output.
Subsample correction shifts the estimated event time. ADC conversion and
downstream buffering add their own delays.

Simulate and export
-------------------

.. code-block:: python

   import numpy as np
   import DeepPeak as dp

   print(dp.fpga.available_models())  # ("unrolled", "waveform")
   pipeline = dp.fpga.Pipeline(model="unrolled", baseline=200, spacing=6)
   print(pipeline)
   print(pipeline.weights_path, pipeline.weights_sha256)
   ticks = np.arange(768)
   pulse = np.exp(-0.5 * ((ticks - 320) / 30) ** 2)
   adc = np.rint(200 + 4096 * pulse).astype(np.int16)
   words = pipeline.run(adc=adc)
   peaks = words["event"]
   times = words["index"][peaks] + words["offset"][peaks] * pipeline.spacing / 4096
   print(times, words["height"][peaks], pipeline.resources)
   pipeline.export(directory="rtl")

The default unrolled CNN loads stream.npz with 643 learned parameters
including biases. Spacing changes tap positions and leaves weights unchanged.
Supply a compatible archive with the weights argument to override the bundled
parameters. The exported config.json records the model, archive filename,
SHA-256 digest and parameter count so you can identify the exact file used.

Set the pedestal in counts from quiet samples before export. A unit pulse
rises 4096 counts above it. Adjust gain upstream for your instrument.
The default smoother spans nine clocks, with half weight at its ends.
Spacing one disables smoothing. Signed weights have 6 fractional bits,
activations have 12 and 32-bit sums have 18. Each layer adds 32 before
shifting right six bits, rounding ties upward, then saturates.

Connect the core
----------------

Assert synchronous active-high ``rst`` for at least one rising edge.
It clears history and discards pending outputs. The first subsequent tick
has index zero. ``in_valid`` low inserts a missing sample and advances time.
Missing inputs use the pedestal and missing intermediate values use zero.
Keep clocking with ``in_valid`` low for the full latency to drain a capture.
Edge padding and gaps can bias measurements near missing data.

Read the following fields on ``out_valid``. Use ``peak`` to select events.

* ``sample_index`` is an unsigned 32-bit tick counter wrapping modulo 2³².
* ``offset * spacing / 4096`` corrects the index in ticks, within one tap interval.
* ``width * 4 * spacing / 4096`` estimates Gaussian sigma in ticks.
* ``height`` and ``error`` are counts above baseline and a learned estimate
  of absolute height error. The latter has no guaranteed coverage.
* ``logit`` is signed with 12 fractional bits. ``score / 65535`` approximates
  its sigmoid through an eight-bit lookup. It is uncalibrated.

Events require a logit at least equal to the threshold (default code -4096)
and a local maximum within one tap interval on either side. Earlier ties
win. Adjacent event indices are at least ``spacing + 1`` ticks apart.

For an optional 16-entry synchronous FIFO, connect ``peak`` to ``push`` and
``{sample_index,logit,score,height,offset,width,error}`` to ``payload``.
Share the core clock and reset. Consume ``data`` when ``valid && ready``.
A full queue accepts a simultaneous pop and push. Otherwise it drops the
newest event and latches ``overflow`` until reset. The queue never stalls
the ADC. Its readout delay depends on the consumer.

Verify hardware
---------------

Run these commands in the export directory with Verilator and Yosys.
Use either clock constraint file with your implementation tools. Supply
the board pin assignments and I/O timing separately.

.. code-block:: bash

   verilator --binary --timing -CFLAGS -std=c++20 --top-module tb deeppeak.sv tb.sv
   ./obj_dir/Vtb
   verilator --binary --timing -CFLAGS -std=c++20 --top-module tb_fifo event_fifo.sv tb_fifo.sv
   ./obj_dir/Vtb_fifo
   yosys -p 'read_verilog -sv deeppeak.sv; hierarchy -check -top deeppeak; proc; opt; wreduce; opt; check -assert; stat'

The testbench compares every valid field, index and flag with integer
vectors including midstream reset, missing samples and full-scale inputs.
Yosys 0.72 retained 423 multiplier and 628 adder cells for the default
zero-pedestal core after the above passes. These are generic operations.
Check DSP, LUT, register and routing budgets before committing to a device.

Training and held-out checks
----------------------------

From a checkout with TensorFlow installed, reproduce training and run
the benchmarks against the bundled weights with the following commands.

.. code-block:: bash

   python tools/train_stream.py --output trained.npz
   python tools/benchmark_stream.py
   python tools/benchmark_stream.py --spacing 7

Training used seed 1819, 12,000 batches of 128 synthetic 64-point windows
at the tap interval and quantization-aware gradients. Load a retrained
archive with ``Pipeline(weights="trained.npz")``. No labelled experimental
recordings have been evaluated.

The tables use the same held-out synthetic streams (seed 1820). Each row
contains 128 consecutive 384-tick windows with Gaussian noise of standard
deviation 0.01 to 0.07 units, pulse heights 0.4 to 1.35 units and a zero
pedestal. Numeric inputs denote the separation of two equal-width pulses
in ticks. Exact recovery requires a one-to-one match within 12 ticks
for every event and no extras. Mean absolute errors cover matched peaks
only. Close pairs remain ambiguous. At a 24-tick gap the matching
tolerance is half the separation, so inspect height errors as well.

.. csv-table:: Default spacing of six ticks
   :file: benchmarks/stream.csv
   :header-rows: 1

.. csv-table:: Wider spacing of seven ticks
   :file: benchmarks/stream7.csv
   :header-rows: 1

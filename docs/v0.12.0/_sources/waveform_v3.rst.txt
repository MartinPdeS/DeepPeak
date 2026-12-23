Five simultaneous waveform outputs with V3
=============================================

Start with :doc:`a 200 µs record <gallery/inverse/waveform_v3>`. The
three waveform heads estimate the signal a narrower Gaussian response
would produce. Each preserves isolated peak height, so area changes.
The input should contain positive pulses of approximately common width.

Calibration and inference
-------------------------

Use a separate recording with a known sample rate, quiet gaps and at
least three isolated pulses. Inspect the response, background, width
distribution and noise spectrum before freezing the model.

.. code-block:: python

   import DeepPeak as dp

   calibration = dp.Calibration.from_trace(trace=controls)
   calibration.plot()
   model = dp.models.WaveformV3.from_calibration(calibration=calibration)
   result = model.deconvolve(trace)
   result.plot(show_uncertainty=True)

The calibration rejects nearby maxima and atypical widths before fitting
individual Gaussians. Unresolved blends can still bias it. The median
pedestal and 90th percentile height set the input scale. The standard
error in **sigma_uncertainty** assumes independent, approximately normal
width scatter. **baseline_drift** measures the central 90% baseline span.
Use **new.changed(reference=calibration)** to flag a width change exceeding
both 5% and three combined standard errors at the same sample rate.

.. list-table::
   :header-rows: 1

   * - Output in signal units
     - Interpretation
   * - result.high_resolution
     - Target σ of 0.18 times the input σ. Sensitive to sampling phase.
   * - result.deconvolved
     - Main output at 0.26σ. Used for timing and reconvolution.
   * - result.high_fidelity
     - Broader target at 0.35σ. Close pulses may merge.
   * - result.amplitude
     - Predicted pulse height trained locally around true arrivals.
   * - result.uncertainty
     - Estimated 90th percentile of absolute main-output error per sample.

The error band is empirical. On the weak-neighbour test it covered only
72.8% of active samples for Precision. V3 provides no ambiguity score.
The offline event reader uses a 20% height floor and half the input noise
RMS as prominence, capped at the floor. Second differences estimate
white noise. Override prominence for colored noise. Positions use parabolic
interpolation and heights use the amplitude head at the selected sample.

What the benchmark measures
---------------------------

Read the complete table with **dp.models.leaderboard()**. Each condition
uses 512 independent 128-sample simulations shared between models. The
following values require exactly two detections, both within two samples
and both heights within 10%. Input σ is five samples, heights are uniform
from 0.45 to 1.3 reference units and Gaussian noise RMS is 0.035.
Both networks use the updated offline prominence rule.

.. list-table::
   :header-rows: 1

   * - Gap in samples
     - Configured σ
     - V2
     - V3 Precision
   * - 4
     - 5
     - 25.8%
     - 23.0%
   * - 6
     - 5
     - 54.1%
     - 54.9%
   * - 8
     - 5
     - 82.0%
     - 87.5%
   * - 10
     - 5
     - 95.1%
     - 96.7%
   * - 8
     - 4.5
     - 17.8%
     - 47.7%
   * - 8
     - 5.5
     - 19.5%
     - 50.0%

V2 has lower main waveform RMSE at all four nominal gaps. In the 4:1
height test the weaker event can fall below threshold. Only 4.1% of
eight-sample pairs pass for V3 Precision. At a separation of 1.6σ,
Precision recovers 71.9%, 91.0% and 63.5% for σ of 3, 8 and 12 samples.
At σ of 12 it produces 128 unmatched detections across 512 doublets.
Blank rows use gap −1 and singles use zero. Coverage counts target samples
above 0.05 reference units. The two unlabelled recordings from one run
are used only for transfer checks. They cannot establish accuracy.

Fixed-latency deployment
------------------------

Follow :doc:`hardware selection <gallery/fpga/select_v3>` or export
**model.to_fpga().export(directory="rtl")**. The width selects a narrow
bank below four samples, a native bank from four through six and a wide
bank above six through twelve. Gain and bias conditioning fold into the
coefficients before export. Re-export when calibration changes.

At σ of five and RMS 0.035, Nano, Standard and Precision respectively
use 99, 399 and 1199 nonzero products with delays of 33, 61 and 66 clocks.
All accept one signed 16-bit word per clock, with 4096 counts per reference
height. Wide banks increase delay. Check **core.report()** for the selected
configuration. Product counts are conservative structural estimates.
Verify timing and DSP utilization after mapping to the target device.

The AXI wrapper carries the main waveform on m_axis_tdata and the four
named auxiliary outputs in parallel with the same validity and index.
The optional V3 peak reader adds 15 clocks. It reads strict maxima and
parabolic timing from the main output and aligns the separate height head
to each selected sample. It uses a fixed threshold without offline prominence.

See :doc:`registered recovery under width errors <gallery/fpga/compare_recovery>`.
The optimizer ranks feasible configurations by mean **hardware_joint** at
four separations and two true-width shifts, breaking ties by RMSE then
products. It tries uniform, mixed, pruned and power-of-two coefficients.
Use independent trials after selection. Synthetic validation scores do
not establish performance on your instrument.

Reproduction
------------

Run **python tools/evaluate_v3.py --check** against the packaged CSV.
To retrain, run **python tools/train_v3.py --profile precision** first,
then repeat with **--band narrow --steps 4500** and **--band wide --steps 4500**.
Repeat for standard and nano. The native training uses two 8000-step
phases with gradual sparsification. Training includes width errors,
asymmetric tails, drift, colored noise, clipping and ADC quantization.
The optional **--response** accepts a separate, isolated one-dimensional
NumPy pulse sampled at σ of five. Packaged weights use synthetic data only.

Train for a stable instrument response
======================================

When isolated pulses repeat with nearly the same shape, train once on
your own instrument. The model learns to sharpen overlapping copies of
the measured shape. It can retain a reproducible asymmetric flank or
small electronic tail within the calibration window.
:doc:`Run the example with synthetic controls <gallery/inverse/instrument_training>`.

Calibrate and train
-------------------

Use isolated positive pulses from a separate acquisition, recorded at the
same gain, sample rate and baseline as the data you will analyze. Include
a range of heights and quiet regions on both sides. Inspect several dozen
pulses if possible. Avoid clipping, close neighbours and changes in gain.

.. code-block:: python

   import DeepPeak as dp

   controls = dp.Trace.from_csv("controls.csv", time_unit="s", signal_unit="V")
   instrument = dp.Instrument.from_trace(trace=controls)
   instrument.plot()
   model = instrument.train(n_signals=1_000_000, seed=461391)
   model.save("my_instrument.npz")

The fit uses Gaussian centers to align isolated references. The median
of their aligned, height-normalized samples gives the empirical response.
Its origin is the alignment center. For asymmetric signals the voltage
maximum can occur earlier or later. An independent timing reference is
necessary to infer absolute arrival times from this convention.

The calibration step requires at least three accepted pulses and rejects
poor Gaussian alignment. Inspect the response and width scatter. Strong
asymmetry, long tails outside about three standard deviations, saturation
and changing pulse shapes can invalidate the template. The nominal width
must be between two and 64 samples. The model fixes the measured response,
pedestal, sample rate, amplitude scale and network parameters at training.

Use the saved network
---------------------

.. code-block:: python

   model = dp.models.InstrumentModel.load("my_instrument.npz")
   trace = dp.Trace.from_csv("measurement.csv", time_unit="s", signal_unit="V")
   result = model.deconvolve(trace)
   waveform = result.deconvolved
   result.plot(show_uncertainty=True)

   events = result.events
   print(events.positions, result.timing_uncertainty)  # samples
   print(events.amplitudes, events.uncertainty)  # signal units
   print(events.ambiguous)

The network returns one nonnegative sample above pedestal per input
sample. Its target preserves isolated heights and sharpens each pulse
to a Gaussian with 26% of the measured width. Area changes. A regularized
frequency-domain transfer estimates the measured signal from the neural
waveform. Check the residual and allow for padding within five widths of
each edge. A small residual alone cannot establish the true event count.

Event extraction starts at waveform maxima above 8% of reference height
with at least 3.5% prominence. Set different thresholds with
``result.detect(threshold=..., prominence=...)``. Joint least squares
uses shifted copies of the measured response and positive heights.
The fit discards candidates below the height threshold and retries the
remaining group. Dense groups of more than 12 candidates, failed fits
and fits pinned to a bound retain neural estimates with ambiguity flags.
Request ``result.detect(interpolate=False)`` for unrefined maxima.

Interpret the errors
--------------------

The network learns a sample error scale targeting the 90th percentile
of absolute error on synthetic windows. The fitted events use local
standard errors from the joint time and height Jacobian. These condition
on the selected events, constant shape and independent noise. They exclude
shape drift, calibration errors and missed events. NaN indicates an
unavailable estimate. Neither type of error has validated coverage on
experimental data. Compare a subsequent control acquisition with
``new_instrument.calibration.changed(reference=instrument.calibration)``
to check for a width shift, and inspect both shapes for other changes.

Training and validation
-----------------------

NumPy trains the network on CPU in batches of at most 192 windows.
It projects shifted copies of the response onto 16 singular vectors
and varies timing, heights, overlap and noise level. The simulated noise
uses the baseline power spectrum. Four hidden layers predict the central
waveform sample and its error scale. A million windows means a million
independent synthetic examples. Original controls remain separate from
the measurement. This offline model has no RTL export.

The table reports 256 independent test records per condition. In the
asymmetric simulation the two Gaussian flanks have widths of 4 and 6.5
samples. In the symmetric simulation both widths are five samples.
Each instrument used 128 separate calibration pulses and one million
training windows. The synthetic acquisition rate was 2 MHz with 3 mV
white noise. All models received the same measurements and calibration
scales. Each readout used its own event estimator. Success requires
exactly two events, both times within two samples and both heights
within 10%. Independent uniform heights span 68 to 190 mV except in
the weak case where the second is one quarter of the first.

.. csv-table:: Joint recovery on simulated records (%)
   :header: "Response", "Gap (samples)", "Scientific Adaptive", "Scientific Gaussian", "Instrument"

   Asymmetric,4,6.6,0.0,29.7
   Asymmetric,6,8.6,0.0,91.0
   Asymmetric,8,73.4,69.1,99.6
   Asymmetric,"8 (4:1)",3.9,30.9,71.5
   Gaussian,4,34.4,38.3,23.4
   Gaussian,6,66.4,80.5,78.1
   Gaussian,8,96.9,98.8,100.0
   Gaussian,"8 (4:1)",58.2,66.0,62.5

At eight samples with asymmetric pulses the direct neural waveform RMSE
was 2.18 mV for the instrument model, 7.04 mV for Adaptive and 6.13 mV
for Gaussian. With symmetric pulses it was 2.77, 2.06 and 1.94 mV
respectively. For a stable Gaussian instrument, compare against
:doc:`Scientific Gaussian <scientific_model>` before switching.
These results come from the analytic simulators. Verify performance
on independent experimental controls before relying on the estimates.

.. code-block:: bash

   python tools/evaluate_instrument.py --output instrument.csv --save-models

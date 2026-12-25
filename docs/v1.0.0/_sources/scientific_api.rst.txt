One trace, interchangeable detectors
=====================================

Start with measured samples and a sampling rate. DeepPeak converts voltages
to volts and rates to Hz. A trace created with only ``dx`` retains its native
coordinate convention. Give a sampling rate to use physical durations.

.. code-block:: python

   import numpy as np
   import DeepPeak as dp
   from TypedUnit import ureg

   samples = np.arange(128)
   centers = np.array([40.2, 54.1])
   components = np.exp(-0.5 * ((samples[:, None] - centers) / 4) ** 2)
   trace = dp.Trace(signal=(components @ [100, 80]) * ureg.mV, sampling_rate=10 * ureg.MHz)
   locator = dp.detectors.Prominence(prominence=25 * ureg.mV)
   events = trace.detect(locator)
   print(events.times.to("us"), events.observed_values.to("mV"))

``locator.detect(trace)`` and ``dp.Pipeline(detector=locator).run(trace).detection``
use the same contract. The trace stores numeric samples in ``signal`` and
quantities in ``values``. Trace methods return new objects and record processing
in ``metadata["history"]``. For example, ``trace.lowpass(cutoff=2 * ureg.MHz)``
applies a zero-phase filter. Normalizing removes the voltage unit.
Use ``trace.plot()``, ``trace.plot.spectrum()``, ``trace.plot.distribution()`` and
``trace.plot.autocorrelation()`` to inspect the trace.

Refine candidates
-----------------

.. code-block:: python

   kernel = dp.kernels.Gaussian(sigma=400 * ureg.ns)
   refiner = dp.refiners.LeastSquares(kernel=kernel, optimize_width=True)
   hybrid = dp.detectors.Hybrid(locator=locator, refiner=refiner)
   fitted = trace.detect(hybrid)
   selected = fitted.filter(minimum_amplitude=50 * ureg.mV, exclude_ambiguous=True)
   print(selected.to_dataframe())
   figure = fitted.plot.reconstruction()

Call ``refiner.refine(trace=trace, candidates=events)`` to reuse a candidate
set. The fit keeps the proposed count. Inspect ``fitted.is_ambiguous`` and
``fitted.residuals()`` to check identifiability and missing components.
Positions are fractional sample numbers. Indices are rounded, times use
the measured coordinate grid, and widths are in samples. Prominence heights
are differences from a contour. Fitted amplitudes estimate individual
components. A score measures the locator output and has no probability
interpretation. Missing scores or uncertainties are NaN.

Use ``events.save(path)`` and ``dp.Events.load(path)`` to retain the source
trace, units and model parameters. CSV and Parquet store numeric columns.
The ``times`` column is in seconds for physical traces. For voltage traces
amplitude columns are in volts.

Simulate independent recordings
-------------------------------

.. code-block:: python

   simulator = dp.Simulator(sampling_rate=1 * ureg.MHz, duration=128 * ureg.us, seed=42)
   beads = dp.Population(
       name="beads",
       arrival=dp.arrivals.Poisson(rate=3000 * ureg.Hz),
       kernel=dp.kernels.Gaussian(amplitude=1 * ureg.V, sigma=4 * ureg.us),
   )
   instrument = dp.Instrument(noise=[dp.noise.Gaussian(std=5 * ureg.mV)])
   dataset = simulator.generate(n_traces=16, populations=[beads], instrument=instrument)
   training, validation, testing = dataset.split(seed=42)
   print(training, validation, testing)

The simulator draws centers between the first and last sample and keeps
edge-truncated components. Bare kernel widths in simulation are seconds.
Use explicit quantities when sharing kernels with detectors, which accept
bare widths in samples. Gaussian widths and heights accept
``dp.distributions.Uniform`` and ``dp.distributions.LogNormal``. Noise sources
are applied in order before causal filtering and quantization. Clean targets
describe the original pulses. Causal electronics can delay detected peaks.

For experimental simulation, call ``profile = trace.characterize()`` on a
long training recording with isolated pulses. Inspect ``profile.plot()``,
``profile.isolated_fraction`` and ``profile.width_distribution``. Save and
reload with ``profile.save(path)`` and ``dp.SignalProfile.load(path)``.
``dp.Simulator.from_profile(profile).generate(n_traces=32)`` provides arrival
counts and clean traces. It lacks individual Gaussian parameter labels.
Separate recordings before estimating profiles. Simulations drawn from
one profile share its assumptions.

Compare and train
-----------------

.. code-block:: python

   benchmark = dp.Benchmark(
       detectors={"Prominence": locator, "Adaptive": dp.detectors.Adaptive(threshold_sigma=5)},
       dataset=testing,
       tolerance=2 * ureg.us,
   )
   report = benchmark.run()
   print(report.summary())
   sweep = benchmark.sweep(
       snr_db=[10, 20], relative_separation=[1, 2, 3], amplitude_ratio=[1], repetitions=8,
   )
   figure = sweep.plot.resolution_map()

A sweep generates new sigma-five Gaussian doublets on a 128-sample grid
with the dataset's sampling interval. A report contains one row per method
and condition. Its timing errors are in samples. Grouped splits and recall
intervals operate on acquisition IDs. Give all windows from one source
the same ID when constructing ``dp.Dataset`` manually.

Install the ML extra for this small interface demonstration. Assess accuracy
using independent, representative acquisitions before deployment.

.. code-block:: python

   model = dp.models.DeepPeakNet(filters=8, dilation_layers=3)
   trainer = dp.Trainer(model=model, batch_size=4, learning_rate=0.001)
   result = trainer.fit(training=training, validation=validation, epochs=2, early_stopping=1)
   print(result.best_epoch, result.training_duration)
   figure = result.plot.predictions(trace=testing[0])

Use ``dp.models.WaveNet()``, ``dp.models.DenseNet()`` or ``dp.models.UNet1D()``
for smoothed event-location regression. Their input lengths are inferred
during fitting. DeepPeakNet uses a six-channel target and requires clean
waveforms, one event at most per sample and Gaussian sigma between one and
nine samples. The trainer checks these constraints. Restore a saved result
with ``dp.TrainingResult.load(path)`` after ``result.save(path)``.

Analyze CSV acquisitions
------------------------

For a two-column recording with a header and optional parenthesized unit
row, use ``dp.Trace.from_csv(path)``. By default the first column is time in
seconds. Set ``time_column``, ``signal_column``, ``time_unit`` and
``signal_unit`` for other layouts. The time grid must be uniform to 0.2%.

.. code-block:: python

   experiment = dp.Experiment.from_folder(
       "data/run_5_ref", filename_pattern="dilution_{dilution}x_{replicate}.csv",
   )
   comparison = experiment.compare(
       detectors={"Fixed": dp.detectors.Prominence(prominence=35 * ureg.mV),
                  "Adaptive": dp.detectors.Adaptive(threshold_sigma=8)},
   )
   print(comparison.to_dataframe())
   figure = comparison.plot.dilution_linearity()

The example requires local recordings. A short interarrival interval in
``comparison.plot.coincidence(window=1 * ureg.us)`` is a proxy for coincidence.
It cannot reveal undetected events. For pretrained flow inference use
``dp.detectors.Neural.from_pretrained("deeppeak-flow")`` on voltage traces
at 125 MHz. It subtracts the recording median, scales by 0.15 V and
downsamples by six, then returns positions on the original grid. Raw numeric
arrays are assumed to be preprocessed. The separate transfer study in
:doc:`model_cards` used a baseline fixed from the training recording.

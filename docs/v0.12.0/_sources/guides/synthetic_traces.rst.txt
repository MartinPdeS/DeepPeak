Simulate labelled pulses
========================

Use simulation to check where a detector misses a pulse or splits it into
several events. Here each pulse has a standard deviation of four samples.
Its height is 100 mV and the additive noise standard deviation is 5 mV.

.. code-block:: python

   import DeepPeak as dp
   from TypedUnit import ureg

   simulator = dp.Simulator(sampling_rate=1 * ureg.MHz, duration=1 * ureg.ms, seed=42)
   beads = dp.Population(
       name="beads",
       arrival=dp.arrivals.Poisson(rate=4000 * ureg.Hz),
       kernel=dp.kernels.Gaussian(amplitude=100 * ureg.mV, sigma=4 * ureg.us),
   )
   instrument = dp.Instrument(noise=[dp.noise.Gaussian(std=5 * ureg.mV)])
   data = simulator.generate(n_traces=32, populations=[beads], instrument=instrument)
   print(data.signals.shape)  # (32, 1000)
   print(data.labels.sum())

Compare with known event times
------------------------------

.. code-block:: python

   detectors = {
       "Prominence": dp.detectors.Prominence(prominence=30 * ureg.mV),
       "Adaptive": dp.detectors.Adaptive(threshold_sigma=5),
   }
   report = dp.Benchmark(detectors=detectors, dataset=data, tolerance=2 * ureg.us).run()
   print(report.summary())

Rows are independent recordings and columns are samples. The event lists
retain fractional positions and individual pulse heights. Several arrivals
can land in one sample. The count array retains their multiplicity.

A seed reproduces this experiment. Change it for a fresh test set after
selecting thresholds. For measured signals split whole acquisitions before
estimating pulse morphology or noise. See :doc:`/benchmarks` for the
matching rule and :doc:`/scientific_api` for labelled training data.

Getting started
================

Detect peaks in one trace
-------------------------

.. code-block:: python

   from DeepPeak import HeightPeakTrigger, Trace, detect_peaks

   trace = Trace(signal=[0.0, 0.2, 1.4, 0.1, 0.0], dx=1e-6)
   events = detect_peaks(trace, trigger=HeightPeakTrigger(height=1.0))
   times_seconds = trace.coordinates(events.peak_indices)  # [2e-6]
   observed_values = events.peak_values                    # [1.4]

See :doc:`guides/experimental_traces` to load a measured time axis, filter a
CSV acquisition, or run the same detector in a pipeline.

Configuration objects
---------------------

Use frozen, validated configuration objects instead of repeating long keyword
argument lists:

``TraceConfig``
   Common sequence length, normalization, and sampling-rate settings.

``DetectionConfig``
   Trace settings plus detector trigger and CNN amplitude-recovery settings.

``SeriesConfig``
   Trace settings plus dilution-series concentration, row count, and filter
   settings.

``PlotConfig``
   Figure size, resolution, title, and non-interactive display behavior.

Invalid values fail early, for example ``TraceConfig(sequence_length=0)``
raises ``ValueError``. Configuration objects are immutable, so create a new
configuration when a workflow needs different settings.

Choosing an API layer
---------------------

For a single signal, start with ``detect_peaks``. For repeated
measurements, use ``StandardDilutionSeries`` or ``FlashDilutionSeries`` with a
``SeriesConfig``. For visualization, import functions from
``DeepPeak.plotting`` to keep analysis and presentation concerns separate.

See the :doc:`examples` for runnable examples and the :doc:`code` page for
the complete API reference.

Comparing direct and neural-deconvolved detection
-------------------------------------------------

The neural stage is optional. Direct detection can be used as the baseline,
while a trained CNN, WaveNet, or U-Net can produce a reconstructed signal for
the second branch:

.. code-block:: python

   from DeepPeak.analysis import TraceComparisonAnalyzer
   from DeepPeak.core import Trace
   from DeepPeak.detection import HeightPeakTrigger

   comparison_analyzer = TraceComparisonAnalyzer(
       standard_trigger=HeightPeakTrigger(height=0.05),
       deconvolver=trained_deconvolution_model,  # or None
       sequence_length=1_000,
   )
   comparison = comparison_analyzer.compare(trace)

   direct_arrivals = comparison.distribution("arrival", "standard")
   deconvolved_arrivals = comparison.distribution("arrival", "deconvolved")
   amplitude_change = comparison.compare_distribution("amplitude")
   width_change = comparison.compare_distribution("width")

The comparison object uses the same detector-result contract in both branches.
It reports means, medians, quantiles, count differences, Wasserstein distance,
and Kolmogorov-Smirnov statistics for arrival-time, amplitude, and width
distributions. With ``deconvolver=None``, the direct branch remains available
without requiring a neural model.

The reconstruction model should be trained against clean pulse traces. For a
WaveNet-style model, use a linear output head and a regression loss:

.. code-block:: python

   from DeepPeak.models import WaveNet

   model = WaveNet(
       sequence_length=1_000,
       output_activation="linear",
       loss="huber",
   )
   model.build()
   model.fit(noisy_signals, clean_signals)

For multiple traces, use ``compare_many`` and aggregate the distributions:

.. code-block:: python

   series_comparison = comparison_analyzer.compare_many(traces)
   arrival_summary = series_comparison.summary("deconvolved")["arrival"]
   all_improvements = series_comparison.compare()

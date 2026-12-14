Analyze experimental traces
===========================

Load an exported trace, remove its DC component, optionally filter it, and
inspect detected peaks:

.. code-block:: python

   from DeepPeak.io import CsvTrace

   trace = CsvTrace("measurement.csv")
   trace.remove_dc()
   trace.low_pass_filter(bandlimit=1_000)
   peaks = trace.find_peaks(prominence=0.05)  # in measured signal units
   times_seconds = trace.x[peaks.peak_indices]
   heights = peaks.peak_values
   widths_in_samples = peaks.width_samples
   figure = trace.plot_overview(end_idx=50_000, nbins=80)
   figure.savefig("trace-overview.svg", bbox_inches="tight")

Before batch analysis, verify the time unit, sampling interval, header names,
and polarity on several files. Fit thresholds on a development subset and
report performance on held-out traces to avoid optimistic estimates.


Each processing step consumes the current processed samples.
``trace.reset_processing()`` restores the raw acquisition.
The CSV units row supplies the time unit. Peak coordinates index that measured
axis and retain the acquisition start time. The CSV local-maximum detector
accepts absolute height, local prominence, or both. Its widths are measured
at a specified fraction of prominence (``rel_height``).

For threshold-crossing events, use the same trigger with a CSV or an array:

.. code-block:: python

   from DeepPeak import Pipeline, SigmaPeakTrigger, StandardTraceAnalyzer, detect_peaks

   measured = trace.to_trace()
   trigger = SigmaPeakTrigger(sigma=5.0)
   events = detect_peaks(measured, trigger=trigger)
   times_seconds = measured.coordinates(events.peak_indices)

   detector = StandardTraceAnalyzer(std_trigger=trigger)
   result = Pipeline(detector=detector).run(measured)

For this trigger, width counts the samples from event start through closure.
The pipeline calls the detector once. An optional ``analyzer(trace, detection)``
can compute downstream measurements, returned in ``result.record``.

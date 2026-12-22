Measure a CSV recording
=======================

Check the first few rows of the instrument export. DeepPeak accepts a header,
an optional row of parenthesized units and uniformly spaced samples. This
example uses microseconds and millivolts. Save the following as ``trace.csv``.

.. code-block:: text

   Time,Channel A
   (us),(mV)
   10.0,12
   10.5,102
   11.0,12
   11.5,72
   12.0,12

Read the measured coordinates
-----------------------------

.. code-block:: python

   import DeepPeak as dp
   from TypedUnit import ureg

   trace = dp.Trace.from_csv("trace.csv", time_column="Time", signal_column="Channel A")
   detector = dp.detectors.Prominence(prominence=50 * ureg.mV)
   events = trace.detect(detector)
   print(events.times.m_as("us"))             # [10.5 11.5]
   print(events.observed_values.m_as("mV"))  # [102.  72.]
   print(events.amplitudes.m_as("mV"))        # [90. 60.]

The time axis retains its 10 µs origin. The 12 mV baseline contributes to
both observed heights. Subtracting the local contour gives the two
prominences. With no units row, pass ``time_unit="us"`` and
``signal_unit="mV"`` explicitly. Bare times default to seconds.

Check the acquisition
---------------------

Use ``trace.plot()`` to inspect polarity and clipping. Compare
``trace.sampling_rate`` with the acquisition settings. The CSV reader rejects
non-increasing timestamps and step variations above 0.2%. Investigate gaps
before resampling. A filter cannot recover samples lost during acquisition.

The example above is too short to estimate a reliable noise spectrum.
On a long recording inspect ``trace.plot.spectrum()`` and retain the original
trace when processing a copy. :doc:`Compare two triggers
</gallery/detection/compare_triggers>` before fixing a decision rule.

For dilution series, see :doc:`the folder workflow </scientific_api>`.
Agreement between two detectors on unlabelled recordings measures
consistency. Event-level accuracy requires independent reference times.

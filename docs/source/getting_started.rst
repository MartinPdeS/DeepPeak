Get started
===========

DeepPeak works with one-dimensional traces. This first measurement finds
two peaks, converts their sample indices to time and reads the voltage at
each index. It runs without a neural model.

Install DeepPeak
----------------

Use Python 3.10 or later. The experimental API in this example requires
DeepPeak 0.7.0 or later.

.. code-block:: bash

   python -m pip install "DeepPeak>=0.7.0"

For pretrained detectors and training, use
``python -m pip install "DeepPeak[ml]>=0.7.0"``.

Measure two arrival times
-------------------------

.. literalinclude:: ../snippets/detect.py
   :language: python
   :start-at: import numpy

A 2 MHz acquisition takes a sample every 0.5 µs. The peaks at indices
2 and 5 arrive at **1.0 and 2.5 µs**. Their observed voltages are **140 and
80 mV**. Prominence measures the rise from a local contour. On a drifting
baseline, this can differ substantially from the voltage at the maximum.

Inspect the result
------------------

.. code-block:: python

   print(events.to_dataframe())
   selected = events.filter(minimum_amplitude=100 * ureg.mV)
   print(selected.indices)  # [2]
   figure = trace.plot()

Use ``events.observed_values`` to read samples and ``events.amplitudes`` to
inspect detector estimates. The latter are prominences for this detector.
To display a figure in a script, call ``matplotlib.pyplot.show()``.

Choose your next step
---------------------

* :doc:`Compare height and prominence <gallery/detection/compare_triggers>` on a rising baseline.
* :doc:`Load an experimental trace <guides/experimental_traces>` with measured coordinates.
* :doc:`Work through the scientific API <scientific_api>` from simulation to fitting.
* :doc:`Find the equivalent of an earlier API call <migration>`.

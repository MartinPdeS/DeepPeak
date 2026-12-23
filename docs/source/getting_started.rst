Get started
===========

Start with two overlapping pulses. A pretrained neural network estimates
their arrival times and heights. For separated peaks, the second example
uses a prominence threshold.

Install DeepPeak
----------------

Use Python 3.10 or later. Both examples run on a CPU with the base package.

.. code-block:: bash

   python -m pip install "DeepPeak>=0.10.0"

To train your own networks, install ``DeepPeak[ml]``.

Inspect a deconvolved waveform
--------------------------------

The network returns one voltage value per input sample. See :doc:`conditioned` for calibration and hardware support.

.. literalinclude:: ../snippets/waveform.py
   :language: python

Deconvolve a peak with a neural network
---------------------------------------

The simulated trace contains a 1 V pulse at 20 µs and a 0.6 V pulse at
24 µs. Their sum has one maximum. The detector receives a nominal width
and reference voltage. It estimates the number of pulses from the signal.

.. literalinclude:: ../examples/inverse/apply_neural_deconvolution.py
   :language: python
   :start-at: import numpy
   :end-at: print("NN amplitudes

With ``refine=False`` the network estimates arrivals near 19.88 and
24.03 µs and heights of about 0.90 and 0.54 V. :doc:`Plot the recovered
components <gallery/inverse/apply_neural_deconvolution>` or
:doc:`try the optional fit <gallery/inverse/recover_doublet>`.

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

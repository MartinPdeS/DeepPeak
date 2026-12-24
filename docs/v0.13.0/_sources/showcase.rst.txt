A worked example of pulse recovery
==================================

.. figure:: ../images/overlap-comparison.svg
   :alt: One detected maximum and six reconstructed Gaussian pulses with a residual trace.

   Six simulated centers lie 11 samples apart. The Gaussian standard
   deviation is five samples. The classical baseline reports a single
   maximum in this trace. The hybrid method fits six proposed components.

Read the figure from top to bottom. Crosses mark the simulated component
heights. The fitted curve is a sum of contributions and a local baseline.
The residual below shows what the model leaves unexplained.

Recreate the figure in a checkout with the ML extra using
``python tools/show_overlap.py``. The :doc:`benchmark table <benchmarks>`
reports the full set of traces, including missed events. The
:doc:`scientific background <theory>` explains why a small residual alone
cannot establish that the event count is correct.

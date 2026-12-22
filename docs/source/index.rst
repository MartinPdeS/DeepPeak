DeepPeak
========

The two Gaussian pulses in the illustration are eight samples apart. Each
has a standard deviation of six samples. Their sum has one maximum.
:doc:`Recover both amplitudes <gallery/analysis/overlapping_pulses>` using
the known pulse centers and width.

What are you working with?
--------------------------

* **A recording.** :doc:`Import a CSV <guides/experimental_traces>`, verify
  the time axis and choose a threshold in the instrument's units.
* **A crowded trace.** :doc:`Refine candidate peaks <workflows>` and check
  which heights are sensitive to overlap.
* **A new detector.** :doc:`Simulate labelled events <guides/synthetic_traces>`
  and :doc:`compare methods on the same signals <benchmarks>`.
* **A trained model.** Check :doc:`sampling, normalization and limitations
  <model_cards>` before interpreting its scores.

.. toctree::
   :hidden:
   :maxdepth: 2

   Start <getting_started>
   Guides <guides/index>
   Examples <examples>
   Models <models>
   Validation <resources>
   API <code>

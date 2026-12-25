DeepPeak
========

:doc:`Start with waveform deconvolution <conditioned>` to compare three CNNs,
inspect residuals and choose a hardware configuration.

:doc:`Calibrate your instrument <waveform_v4>`, :doc:`compare V3 and V4 on the same trace <gallery/inverse/waveform_v4>` or inspect the :doc:`model cards <waveform_cards>`.

The two pulses above are eight samples apart. Their sum has one maximum.
:doc:`Run the pretrained network <gallery/inverse/apply_neural_deconvolution>`
to recover both events without supplying their centers. If you already
know the centers, :doc:`solve for their heights directly <gallery/analysis/overlapping_pulses>`.

:doc:`Inspect the direct neural waveform <gallery/inverse/inspect_network>` or
:doc:`resolve a doublet across synchronized detectors <gallery/inverse/joint_channels>`.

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

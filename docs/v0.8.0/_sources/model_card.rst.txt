Document a custom model
=======================

DeepPeak ships six experimental DeepPeakNet checkpoints. Their training
distributions and preprocessing are described in :doc:`model_cards`. If
you train new weights, keep a separate record with each artifact.

.. list-table::
   :header-rows: 1
   :widths: 25 75

   * - Record
     - What another researcher needs
   * - Input
     - Channels, polarity, sampling rate, pulse width range in samples and amplitude units.
   * - Processing
     - Baseline estimate, filtering, resampling, normalization and boundary handling.
   * - Training
     - Architecture, objective, software versions, seeds and stopping rule.
   * - Evaluation
     - Recording IDs in each split, reference labels, tolerance, threshold and uncertainty method.
   * - Limits
     - Failure cases, calibration evidence and acquisition conditions outside the training range.
   * - Distribution
     - File checksum, release identifier, license and instructions for loading the weights.

A per-sample score, a voltage estimate and a probability have different
interpretations. State which quantity each output represents and how it
becomes a row in the event table.

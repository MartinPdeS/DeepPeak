Coding examples
===============

Choose a gallery by the measurement you want to make. Each example includes
downloadable Python and notebook versions.

.. grid:: 1 2 2 2
   :gutter: 2

   .. grid-item-card:: Peak detection
      :link: /gallery/detection/index
      :link-type: doc

      Locate events, compare trigger settings, and inspect detections on a single trace.

   .. grid-item-card:: Synthetic signals
      :link: /gallery/generation/index
      :link-type: doc

      Generate noisy traces with known pulse parameters and choose a pulse kernel.

   .. grid-item-card:: Trace measurements
      :link: /gallery/analysis/index
      :link-type: doc

      Measure arrival times, examine pulse shapes, and recover amplitudes from overlapping pulses.

   .. grid-item-card:: Model training
      :link: /gallery/neural/index
      :link-type: doc

      Build and train reconstruction models, choose a loss, and reload saved weights. Model examples require the DeepPeak ML extra.

Training examples
-----------------

* :ref:`Train WaveNet to recover a clean waveform <sphx_glr_gallery_neural_train_waveform_denoiser.py>`
  fits noisy signals to known clean voltages and compares held-out error against the noisy input.
* :ref:`Train a detector on weak pulses beside strong ones <sphx_glr_gallery_neural_train_close_pairs.py>`
  builds close-pair training data and tests event resolution at a validation-selected threshold.

Detection and measurement examples
----------------------------------

* :ref:`Choose a trigger on a drifting baseline <sphx_glr_gallery_detection_compare_triggers.py>`
  to see which events meet an absolute height or local prominence criterion.
* :ref:`Measure arrival times in a CSV trace <sphx_glr_gallery_analysis_csv_arrivals.py>`
  to carry acquisition time and units through filtering and detection.
* :ref:`Recover amplitudes of overlapping pulses <sphx_glr_gallery_analysis_overlapping_pulses.py>`
  to quantify how much each neighbour contributes at a known pulse center.

.. toctree::
   :hidden:
   :maxdepth: 2

   /gallery/detection/index
   /gallery/generation/index
   /gallery/analysis/index
   /gallery/neural/index

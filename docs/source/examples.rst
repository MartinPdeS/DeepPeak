Coding examples
===============

Start by :doc:`deconvolving the homepage doublet with a pretrained neural
network <gallery/inverse/apply_neural_deconvolution>`. Then
:doc:`compare three networks <gallery/inverse/compare_networks>` on the same
noisy traces. Each example includes a Python script and notebook.

.. grid:: 1 2 3 3
   :gutter: 2

   .. grid-item-card:: Neural deconvolution
      :link: /gallery/inverse/index
      :link-type: doc

      Separate overlapping pulses with a pretrained NN and inspect the effect of fitting.

   .. grid-item-card:: Peak detection
      :link: /gallery/detection/index
      :link-type: doc

      Locate peaks, compare triggers and handle a drifting baseline.

   .. grid-item-card:: Synthetic signals
      :link: /gallery/generation/index
      :link-type: doc

      Generate labelled traces and see how sampling changes a pulse.

   .. grid-item-card:: Trace measurements
      :link: /gallery/analysis/index
      :link-type: doc

      Read recordings, measure noise and recover heights at known centers.

   .. grid-item-card:: Model training
      :link: /gallery/neural/index
      :link-type: doc

      Train a classifier or denoiser and evaluate it on independent signals.

   .. grid-item-card:: FPGA streaming
      :link: /gallery/fpga/index
      :link-type: doc

      Measure latency, choose tap spacing and track missing ADC samples.

.. toctree::
   :hidden:
   :maxdepth: 2

   /gallery/inverse/index
   /gallery/detection/index
   /gallery/generation/index
   /gallery/analysis/index
   /gallery/neural/index
   /gallery/fpga/index

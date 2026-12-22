Methods and further reading
===========================

Signal processing
-----------------

* SciPy's `peak prominence <https://docs.scipy.org/doc/scipy/reference/generated/scipy.signal.peak_prominences.html>`__
  reference explains contour lines and the influence of a restricted search window.
* The `peak width <https://docs.scipy.org/doc/scipy/reference/generated/scipy.signal.peak_widths.html>`__
  reference defines the relative height used for width measurements.
* The `bounded least-squares solver <https://docs.scipy.org/doc/scipy/reference/generated/scipy.optimize.least_squares.html>`__
  reference covers parameter bounds, residual vectors and termination criteria.

Network architectures
---------------------

* van den Oord and colleagues, `WaveNet <https://arxiv.org/abs/1609.03499>`__
  (2016). Read this for dilated convolutions in one-dimensional signals.
* Ronneberger, Fischer and Brox, `U-Net <https://arxiv.org/abs/1505.04597>`__
  (2015). The original image segmentation architecture motivates the encoder,
  decoder and skip connections in one-dimensional variants.

These papers describe the original architectures. For DeepPeak's targets,
weights and measured performance, use :doc:`model_cards` and :doc:`benchmarks`.
When citing a result, record the software revision, detector settings, test
acquisitions, matching tolerance and any preprocessing.

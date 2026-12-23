Neural models
=============

Start with :doc:`direct waveform outputs <gallery/inverse/waveform_v3>`
or :doc:`compare three networks <gallery/inverse/compare_networks>`.
A neural locator can
propose several events where the measured signal has a single maximum.
Its performance depends on pulse width in samples, noise and the amplitude
scale seen during training.

.. toctree::
   :maxdepth: 1
   :caption: Use a model

   waveform_v3
   waveform_v2
   conditioned
   waveform
   inverse
   compact
   pulse_width
   fpga
   model_cards
   model_card

.. toctree::
   :maxdepth: 1
   :caption: Train and evaluate

   neural_workflow
   guides/train_wavenet

For a six-channel model trained through ``dp.Trainer``, see
:doc:`scientific_api`. For complete scripts see :doc:`gallery/neural/index`.

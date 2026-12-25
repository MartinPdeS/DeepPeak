Neural models
=============

For isolated clusters, :doc:`estimate event counts and shared arrival times <joint>`
from one or several synchronized channels.

For stable pulse shapes, start with :doc:`instrument_model`. For pretrained offline analysis, see :doc:`scientific_model`. For streaming, see :doc:`direct waveform outputs <gallery/inverse/waveform_v4>`
or :doc:`compare three networks <gallery/inverse/compare_networks>`.
A neural locator can
propose several events where the measured signal has a single maximum.
Its performance depends on pulse width in samples, noise and the amplitude
scale seen during training.

.. toctree::
   :maxdepth: 1
   :caption: Use a model

   joint
   instrument_model
   scientific_model
   waveform_v4
   waveform_cards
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

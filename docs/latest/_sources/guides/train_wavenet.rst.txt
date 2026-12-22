Choose a WaveNet target
=======================

An event locator and a waveform denoiser answer different questions.
Choose the training target before interpreting the output or selecting
a detector threshold.

Locate individual events
------------------------

Use :doc:`the training example </scientific_api>` with
``model = dp.models.WaveNet()`` to regress smoothed event locations.
A location score is dimensionless. Use a validation acquisition to choose
the threshold, then report event matches on independent test recordings.

:doc:`Train a close-pair detector </gallery/neural/train_close_pairs>` to
see what happens when two arrivals are separated by only a few samples.

Recover a clean voltage trace
-----------------------------

For waveform regression use a linear output head and clean voltage
targets. :doc:`Train a waveform denoiser </gallery/neural/train_waveform_denoiser>`
compares reconstruction error with the noisy input. Apply an explicit peak
detector to the reconstructed voltage before scoring event positions.

Keep the sampling interval, normalization and target definition with the
saved model. See :doc:`/model_card` for the evaluation record.

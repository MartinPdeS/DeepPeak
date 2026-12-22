Recover overlapping pulses
==========================

Start with the model's sampling scale. In the example below each Gaussian has
a standard deviation of five samples. The left-to-right separation is only
11 samples, so local maxima can merge. These APIs are experimental.

.. image:: ../images/overlap-comparison.svg
   :alt: Six simulated Gaussian components, one classical detection and six fitted components

Detect and refine
-----------------

Install the ML extra with ``python -m pip install "DeepPeak[ml]"``.
Use a consistent amplitude scale fixed before evaluation.
For the synthetic models, a typical isolated peak has height near one.

.. code-block:: python

   import numpy as np
   from DeepPeak import Detector, HybridDetector

   samples = np.arange(128)
   centers = np.array([45, 56, 67])
   signal = np.exp(-0.5 * ((samples - centers[:, None]) / 5.0) ** 2).sum(axis=0)
   detector = HybridDetector.from_pretrained("deeppeak-general", sigma=5.0)
   events = detector.detect(signal)
   print(events.to_dataframe())
   figure = events.plot(signal=signal)

The locator returns fractional positions, height, Gaussian sigma, baseline,
an uncalibrated score and an amplitude scale. Weighted classification gives
extra weight to rare positives. The score is unsuitable as a probability.
The hybrid fit holds sigma fixed and jointly estimates centers, nonnegative
heights and a local constant background. It retains the proposed count.
Inspect the residual and the ambiguous flag before using individual heights.
Groups with more than 64 candidates or too few observations use a flagged
fallback. Conditional standard errors assume independent residuals, correct
pulse shape and locally identifiable parameters. They exclude missed events.
A sampled kernel can replace the Gaussian by passing an odd array with its
maximum at the center as ``kernel``. Width is then undefined. Set sigma to the
approximate pulse scale for the separation warning.

Train and fine-tune
-------------------

.. code-block:: python

   from DeepPeak import Trainer

   trainer = Trainer(seed=73)
   signals, labels = trainer.simulate(count=256)
   model = trainer.fit(signals=signals, labels=labels, epochs=2)
   detector = Detector(model=model, threshold=0.4)

Pass an existing locator's ``model`` to Trainer to fine-tune its weights with
a fresh optimizer. Inputs have shape (batch, samples, 1). The six targets
are the event mask, signed fractional sample offset, height, sigma in samples,
baseline and clean signal including baseline. Each sample can hold one event.
The loss combines weighted location cross entropy, masked parameter errors,
a Gaussian height likelihood, baseline error and a reconstructed waveform
error conditioned on the labelled event mask. Consequently that waveform term
does not directly penalize an incorrect count. Split acquisitions before
profiling, windowing or tuning. Reserve independent runs for evaluation.

Characterize a training recording
---------------------------------

.. code-block:: python

   from DeepPeak import SignalCharacterizer

   profile = SignalCharacterizer.from_trace(
       signal=training_volts, sampling_rate=125e6, half_window=180,
       prominence=0.035, acquisition="training-1000x",
   )
   data = profile.generate(n_samples=32, sequence_length=4096, seed=18)
   print(data.signals.shape, data.labels.sum())

The profile uses isolated positive pulses and a median baseline. Arrival
frequency is the detected rate in Hz, subject to threshold and pile-up bias.
Background power is a one-sided Welch density in signal units squared per Hz
from contiguous event-free blocks. The simulator colors white noise on the
same grid and draws Poisson arrivals. Labels count arrivals before holdoff.
Optional settings model shot noise, sinusoidal drift, dead time, quantization
and saturation. Use ``profile.generate_channels`` for shared events with
channel gains, correlated noise and an optional missing-sample mask. Mask
or impute missing data before detection.

Process long recordings
-----------------------

.. code-block:: python

   detector = Detector.from_pretrained("deeppeak-lite")
   for batch in detector.stream(source="signal.bin", chunk_size=100_000):
       print(batch.positions)
   detector.write_csv(source="signal.bin", destination="events.csv")

Binary input defaults to little-endian float32. Each chunk retains only events
whose fitted positions belong to its half-open interval. A 128-sample halo
covers the shipped network. Increase it for wider signals, plateaus or long
groups of overlapping fits. Chunk reconstructions omit contributions from
outside events. Compare with full traces before production use.
Use ``write_parquet`` with the parquet extra, ``detect_batch`` for equal-length
arrays and ``Experiment(detector).run(signals=traces, workers=2)`` for independent
recordings. The export and ML extras enable ``Trainer.export_onnx(path=...)``.
The ONNX graph returns raw channels. Apply the same decoding and threshold as
the Keras pipeline. Throughput depends on hardware, batching and peak density.

See :doc:`model_cards` and :doc:`benchmarks` for operating ranges and scores.


A local CPU check with ``python tools/measure_stream.py`` found the same 2,240
positions within 0.001 sample in full and streamed inference for each
detector on a 262,144-sample synthetic recording. At 8,192 samples per
chunk, classical detection processed 15.6 million samples/s and Lite
137,000 samples/s. Traced Python peaks were 217 kB and 1.07 MB respectively.
These figures exclude native memory, file I/O and warm-up. Measure end-to-end
latency on the target instrument before real-time use.

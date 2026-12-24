Experimental model cards
========================

These six DeepPeakNet checkpoints were trained with TensorFlow 2.20 on
2,048 simulated 128-sample traces each for 12 epochs, using batches of 32,
Adam at 0.002 and gradient clipping at norm one. The architecture has seven
residual dilated convolution blocks. Use float inputs in the training units.
Output scores use a threshold of 0.4. No automatic amplitude normalization is
applied. There is no claim of calibration or clinical validity.

General Gaussian models
-----------------------

Run ``python tools/train_detectors.py`` to retrain. Seed 73 generates up to
four positive pulses in two jittered pairs, independently dropping each with
probability 0.25. Heights range from 0.35 to 1.45 and sigma from 2.5 to 7
samples. Inputs include random baseline offset and slope. The Gaussian noise
standard deviation is uniform between 0.01 and the tabulated maximum.

.. list-table::
   :header-rows: 1

   * - Model
     - Filters
     - Within-pair spacing (samples)
     - Maximum noise
     - Severe overlap recall
   * - deeppeak-general
     - 24
     - 9–24
     - 0.16
     - 94.1%
   * - deeppeak-overlap
     - 24
     - 4–24
     - 0.10
     - 66.7%
   * - deeppeak-low-snr
     - 24
     - 9–24
     - 0.32
     - 83.3%
   * - deeppeak-lite
     - 8
     - 9–24
     - 0.16
     - 85.3%

Names describe training conditions. General performed best at the benchmark's
11-sample spacing. Its precision fell to 43.8% at maximum Gaussian noise and
54.9% on exponential pulses. Check the full :doc:`benchmarks` before choosing.
Estimated amplitude scales can severely underestimate errors under shape
shift. Compare prediction residuals against a noise reference.

Domain-specific simulations
---------------------------

``python tools/train_specialists.py`` uses seed 95 for training and 845
for 128 separate test traces per domain, 24 filters and 6–24 samples within
each pair. Matching allows two samples around integer labels. The test
conditions share the training simulator. Reported F1 values apply only to
those synthetic distributions.

* **deeppeak-flow** uses the median pulse shape from the first 500,000
  samples of the local 1000x dilution file, rescaled to variable widths.
  Noise sigma is 0.015. Synthetic F1 was 0.936 versus 0.873 for the
  classical detector. For the 300x transfer check, subtract the training
  baseline, divide by 0.15 V and downsample by six using a polyphase filter.
  Positions then refer to that reduced grid. The network returned 141
  detections on the first 500,000 original samples. A 35 mV prominence
  detector with a five-sample minimum width returned 145. Neither count
  provides ground truth. These two files come from one reference run.
* **deeppeak-photon** uses Poisson draws with 25 expected counts per unit
  amplitude plus two background counts per bin. Subtract two and divide
  by 25 before adding the normalized baseline. Synthetic F1 was 0.888
  versus 0.783 for the classical detector. This models binned pulse
  intensity and has no independent photon-counting acquisition validation.

The flow training and transfer scripts require local recordings excluded from
Git. Rebuilding the other four Gaussian models needs no experimental files.
The package includes the trained artifacts. Numerical results can vary with
TensorFlow version, hardware and optimizer implementation.

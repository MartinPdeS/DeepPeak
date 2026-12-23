Scientific benchmarks
=====================

For the three CNNs, see the :doc:`waveform resolution study <conditioned>`
and :doc:`original network comparison <waveform>`.

DeepPeak includes a deterministic benchmark covering increasing pulse overlap,
noise, baseline drift, and pulse-shape domain shift. Each trace retains exact
peak locations and amplitudes. Evaluation uses one-to-one Hungarian matching
within a five-sample tolerance and reports precision, recall, mean absolute
timing error, count error, amplitude error, and traces per second.

The assignment first maximizes the number of matches within tolerance,
then minimizes total distance. This corrects an earlier undercount on noisy
traces. At maximum noise the classical result changes from 78 to 86 matches
among 109 events. The 95% recall intervals resample complete traces 1,000
times with seed 1729. They omit variation from retraining.

At the tightest spacing (11 samples, sigma 5), the adaptive prominence
detector found 27 of 102 events. The general model found 96, with no extra
detections, across 24 traces. Its recall interval was 88.8–98.1%. With the
correct Gaussian width supplied, local fitting reduced matched amplitude
mean absolute error from 0.112 to 0.036 in simulation units. The fit has
additional information about pulse shape. Index-only methods report the
observed sample height, which includes noise and neighbouring pulses.

.. image:: benchmarks/benchmark-summary.svg
   :alt: Precision and recall across benchmark conditions
   :width: 100%

Doublet resolution
------------------

.. image:: benchmarks/resolution.svg
   :alt: Event F1 by separation and amplitude to noise ratio

Each cell uses 24 traces with two unit-height Gaussian pulses of sigma
five samples, seed 404. SNR is 20 log10 of isolated amplitude divided by
noise standard deviation. Matching allows two samples. Event F1 includes
partial recovery of pairs and is distinct from the probability of resolving
both. Download :download:`the grid <benchmarks/resolution.csv>` or
:download:`all benchmark conditions <benchmarks/results.csv>`.

Broader comparison
------------------

Run ``python tools/compare_methods.py`` with the ML extra for
:download:`11 methods across the same 25 cells <benchmarks/methods.csv>`.
With equal weight per cell, sparse deconvolution led at mean F1 0.666.
The smoothed derivative method scored 0.590, WaveNet 0.566, DenseNet
0.557, U-Net 0.530 and DeepPeakNet 0.478. The general model's advantage
in the fixed-spacing experiment above does not extend across this grid.

Sparse and Wiener deconvolution use the true Gaussian width, normalized
heights and periodic boundaries. For traces with quiet edges use
``DeepPeak.deconvolve_peaks(signal=signal, sigma=5)`` to try the sparse fit.
The three single-output networks train for 12 epochs on the same simulated
examples as the general model with smoothed location targets and a 0.25
threshold. Architectures differ in capacity, loss and decoding. Treat
these as fixed pipeline comparisons. Neither the decision thresholds
nor the training budgets have been optimized for each cell.

Reproduce the benchmark
-----------------------

From the repository root, run:

.. code-block:: console

   python tools/run_benchmarks.py --pretrained
   python tools/show_overlap.py

Omitting the flag runs only prominence and matched filtering. Use a separate
output directory with ``--output`` to keep the archived comparison. For external
Keras models supply one score per sample and support both 512 and 128 samples.

.. code-block:: console

   python tools/run_benchmarks.py \
      --model DenseNet=artifacts/densenet.keras \
      --model WaveNet=artifacts/wavenet.keras \
      --model U-Net=artifacts/unet.keras

The benchmark runner regenerates ``results.csv`` and ``benchmark-summary.svg``. The
seed, scenario severities, trace count, matching tolerance, and detector
defaults are fixed in the source. The CSV is intentionally small and is the
canonical machine-readable benchmark table.

Calibration and uncertainty
---------------------------

``expected_calibration_error`` measures binary confidence calibration, while
``bootstrap_interval`` supplies deterministic percentile confidence intervals.
Neural studies should report calibration error and 95% bootstrap intervals
alongside point estimates. Models that do not emit probabilities should leave
calibration fields missing rather than reinterpret amplitudes as confidence.

Transfer checks
---------------

Run ``python tools/flow_check.py`` with FlowCyPy installed. A seeded 10 ms
FACSCanto simulation of 100 nm beads yielded 200 arrivals. A 0.4 nV
prominence detector found 191 events and matched 190 within 0.5 microseconds.
This is a simulated acquisition. For the two local CSV files, run
``python tools/transfer_check.py``. Median widths at half prominence were
78.2 and 77.5 samples. See :doc:`model_cards` for normalization, model
limitations and the distinction between synthetic and experimental checks.

.. literalinclude:: benchmarks/results.csv
   :language: text
   :lines: 1-13

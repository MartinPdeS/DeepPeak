API reference
=============

Start with :doc:`scientific_api` for an end-to-end example and :doc:`migration`
for the mapping from earlier entry points.

Waveform recovery
------------------

.. autoclass:: DeepPeak.models.Scientific
   :members: from_calibration, deconvolve, detect

.. autoclass:: DeepPeak.scientific.ScientificResult
   :members: initial, timing, kernel_at, reconvolved, detect, refine_doublets, doublet_resolution

.. autoclass:: DeepPeak.scientific.DoubletResult

.. autoclass:: DeepPeak.models.Streaming
   :members: name

.. autoclass:: DeepPeak.models.Waveform
   :members: from_calibration, deconvolve, to_fpga, select_precision

.. autoclass:: DeepPeak.Instrument
   :members: from_trace, train, simulate, plot

.. autoclass:: DeepPeak.models.InstrumentModel
   :members: save, load, deconvolve, detect

.. autoclass:: DeepPeak.instrument_model.InstrumentResult
   :members: detect, events, timing_uncertainty, uncertainty, reconvolved

.. autoclass:: DeepPeak.Model
   :members: pretrained

.. autoclass:: DeepPeak.models.WaveformV4
   :members: train

.. autoclass:: DeepPeak.instrument_benchmark.InstrumentReport
   :members:

.. autoclass:: DeepPeak.models.WaveformV3
   :members: from_calibration

.. autoclass:: DeepPeak.Optimizer
   :members: run

.. autoclass:: DeepPeak.fpga.Constraints

.. autofunction:: DeepPeak.models.leaderboard

.. autoclass:: DeepPeak.models.WaveformV2

.. autofunction:: DeepPeak.metrics.gaussian_bounds

.. autofunction:: DeepPeak.fpga.interpolate

.. autoclass:: DeepPeak.models.WaveformTiny

.. autoclass:: DeepPeak.models.WaveformXL

.. autoclass:: DeepPeak.models.Sparse

.. autoclass:: DeepPeak.WaveformResult
   :members:

.. autofunction:: DeepPeak.compare

.. autoclass:: DeepPeak.Calibration
   :members: from_pulses, from_trace, plot, changed, sigma_uncertainty, baseline_drift

.. autoclass:: DeepPeak.Simulation
   :members: generate

.. autoclass:: DeepPeak.ADC

.. autoclass:: DeepPeak.resolution.ResolutionReport
   :members:

Scientific workflows
--------------------

.. autoclass:: DeepPeak.Events
   :members: filter, reconstruct, residuals, to_dataframe, save, load

.. autoclass:: DeepPeak.detectors.Prominence

.. autoclass:: DeepPeak.detectors.Adaptive

.. autoclass:: DeepPeak.detectors.Sparse

.. autoclass:: DeepPeak.kernels.Gaussian
   :members: from_isolated


.. autoclass:: DeepPeak.detectors.NeuralDeconvolution
   :members: predict_windows, proposals


.. autoclass:: DeepPeak.detectors.Compact
   :members: predict_raw

.. autoclass:: DeepPeak.detectors.Neural
   :members: from_pretrained

.. autoclass:: DeepPeak.detectors.Hybrid

.. autoclass:: DeepPeak.refiners.LeastSquares
   :members: refine

.. autoclass:: DeepPeak.Simulator
   :members: generate, from_profile

.. autoclass:: DeepPeak.Dataset
   :members: split, detect

.. autoclass:: DeepPeak.Benchmark
   :members: run, sweep

.. autoclass:: DeepPeak.Experiment
   :members: from_folder, analyze, compare


Analysis API
------------

.. autofunction:: DeepPeak.detect_peaks

.. autoclass:: DeepPeak.analysis.StandardDilutionSeries
   :members:
   :undoc-members:
   :show-inheritance:

.. autoclass:: DeepPeak.analysis.FlashDilutionSeries
   :members:
   :undoc-members:
   :show-inheritance:

.. autoclass:: DeepPeak.analysis.TraceAnalyzer
   :members:
   :undoc-members:
   :show-inheritance:

.. autoclass:: DeepPeak.analysis.StandardTraceAnalyzer
   :members:
   :undoc-members:
   :show-inheritance:

.. autoclass:: DeepPeak.analysis.TraceComparisonAnalyzer
   :members:
   :undoc-members:
   :show-inheritance:

.. autoclass:: DeepPeak.analysis.TraceComparisonResult
   :members:
   :undoc-members:

.. autoclass:: DeepPeak.analysis.SeriesComparisonResult
   :members:
   :undoc-members:

.. autoclass:: DeepPeak.analysis.BasePeakTrigger
   :members:
   :undoc-members:
   :show-inheritance:

.. autoclass:: DeepPeak.analysis.NoiseAnalyzer
   :members:
   :undoc-members:
   :show-inheritance:

.. autoclass:: DeepPeak.analysis.PulseShapeAnalyzer
   :members:
   :undoc-members:
   :show-inheritance:

Core result API
---------------

.. autoclass:: DeepPeak.core.Trace
   :members:
   :undoc-members:

.. autoclass:: DeepPeak.core.DetectionResult
   :members:
   :undoc-members:

.. autoclass:: DeepPeak.core.MetricResult
   :members:
   :undoc-members:

.. autoclass:: DeepPeak.core.SeriesResult
   :members:
   :undoc-members:

Analysis errors
---------------

DeepPeak exposes specific exception types for configuration, detector, and
analysis-state failures.

.. autoclass:: DeepPeak.core.InvalidConfigurationError
   :members:

.. autoclass:: DeepPeak.core.InvalidDetectorError
   :members:

.. autoclass:: DeepPeak.core.MissingDetectorError
   :members:

.. autoclass:: DeepPeak.core.AnalysisStateError
   :members:

.. autoclass:: DeepPeak.core.AnalysisInputError
   :members:

Typed configuration API
-----------------------

Configuration objects provide validated, reusable settings for trace
processing, detection, dilution-series workflows, and plotting.

.. autoclass:: DeepPeak.core.TraceConfig
   :members:
   :undoc-members:

.. autoclass:: DeepPeak.core.DetectionConfig
   :members:
   :undoc-members:

.. autoclass:: DeepPeak.core.SeriesConfig
   :members:
   :undoc-members:

.. autoclass:: DeepPeak.core.PlotConfig
   :members:
   :undoc-members:

.. autoclass:: DeepPeak.core.AnalysisConfig
   :members:
   :undoc-members:

.. autoclass:: DeepPeak.core.GenerationConfig
   :members:
   :undoc-members:

.. autoclass:: DeepPeak.core.ModelConfig
   :members:
   :undoc-members:

.. autoclass:: DeepPeak.core.NoiseConfig
   :members:
   :undoc-members:

Pipeline API
------------

.. autoclass:: DeepPeak.Pipeline
   :members:
   :undoc-members:

.. autoclass:: DeepPeak.PipelineResult
   :members:
   :undoc-members:

Plotting API
------------

Plotting is kept in ``DeepPeak.plotting`` and returns Matplotlib figures.

.. autofunction:: DeepPeak.plotting.standard_detection

.. autofunction:: DeepPeak.plotting.wavenet_detection

.. autofunction:: DeepPeak.plotting.standard_detection_with_histogram

.. autofunction:: DeepPeak.plotting.wavenet_detection_with_histogram

Neural-network API
------------------

The trainable WaveNet, DenseNet and UNet1D models accept a
``TrainingConfig`` through ``fit(config=...)`` for reproducible training with
optional early stopping, learning-rate scheduling, deterministic seeds, and
best-model checkpointing.

.. autoclass:: DeepPeak.models.WaveNet
   :members:
   :undoc-members:
   :show-inheritance:

.. autoclass:: DeepPeak.models.DenseNet
   :members:
   :undoc-members:
   :show-inheritance:

.. autoclass:: DeepPeak.models.UNet1D
   :members:
   :undoc-members:
   :show-inheritance:

.. autoclass:: DeepPeak.models.WeightedBinaryCrossentropy
   :no-members:

.. autoclass:: DeepPeak.models.SmoothBinaryCrossentropy
   :no-members:

.. autoclass:: DeepPeak.models.WeightedHuber
   :no-members:

.. autoclass:: DeepPeak.models.ShapeAwarePulseLoss
   :no-members:

.. autoclass:: DeepPeak.models.BinaryIoU
   :no-members:

.. autoclass:: DeepPeak.models.TrainingConfig
   :members:
   :undoc-members:

.. autofunction:: DeepPeak.models.weighted_bce

.. autofunction:: DeepPeak.models.smooth_bce

.. autofunction:: DeepPeak.models.weighted_huber

.. autofunction:: DeepPeak.models.shape_aware_pulse_loss

.. autofunction:: DeepPeak.models.plot_predictions

Signal-generation API
----------------------

``SignalGenerator`` supports optional acquisition effects while keeping the
underlying ``clean_signals`` target available: constant or linearly varying
noise, baseline offsets and drift, finite instrument responses, saturation,
and quantization.

.. autoclass:: DeepPeak.SignalGenerator
   :members:
   :undoc-members:
   :show-inheritance:

.. autoclass:: DeepPeak.Gaussian
   :members:
   :undoc-members:
   :show-inheritance:

.. autoclass:: DeepPeak.NonstationaryGaussianNoise
   :members:
   :undoc-members:
   :show-inheritance:

.. autoclass:: DeepPeak.CorrelatedGaussianNoise
   :members:
   :undoc-members:
   :show-inheritance:

FPGA streaming API
------------------

.. autofunction:: DeepPeak.deconvolve_waveform

.. autofunction:: DeepPeak.fpga.available_models

.. autoclass:: DeepPeak.fpga.Pipeline
   :members:

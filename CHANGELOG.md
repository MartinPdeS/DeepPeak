# Changelog

All notable changes are documented here. DeepPeak follows Semantic Versioning.

## 0.13.0

- Train a waveform network on isolated instrument controls and save the measured response, acquisition scales and weights in one archive.
- Add pretrained Scientific Adaptive and Gaussian networks for offline waveform recovery, including learned response diagnostics and optional Apple silicon acceleration.
- Refine Gaussian doublets at a calibrated five-sample width and estimate timing, height uncertainty and noise-dependent resolution.
- Add WaveformV4 profiles, local width prediction, streaming model selection and FPGA export.
- Compare models on paired synthetic signals with instrument replay, waveform error and joint event recovery benchmarks.

## 0.12.0

- Add WaveformV3 with three waveform resolutions, local height and error estimates. Nano, Standard and Precision each include three width ranges.
- Calibrate from continuous reference traces and select a fixed-latency FPGA configuration using synthetic validation and resource limits.
- Estimate default CNN peak prominence from noise. Set prominence explicitly to reproduce a fixed threshold.
- Export five parallel waveform outputs and align V3 peak heights with the registered peak reader.
- Add a reproducible waveform leaderboard and illustrated examples covering overlap and width errors.
- Fix documentation builds without TensorFlow by letting optional training names participate in standard Python attribute discovery.

## 0.11.0

- Add WaveformV2 with a 0.26σ output target, independent error and noise calibration, and reproducible multi-objective training experiments.
- Refine strict waveform maxima by quadratic interpolation by default. Use `result.detect(interpolate=False)` for sampled positions and heights. Raw waveforms are unchanged.
- Export a fixed-latency FPGA interpolator and an integrated ADC-to-peak path with bit-exact reference simulation.
- Add Gaussian doublet information bounds, held-out resolution and calibration stress studies, and two illustrated examples.

## 0.10.0

- Deconvolve voltage traces directly with pretrained Tiny, Standard and XL networks. Compare waveforms, forward residuals and optional event estimates without TensorFlow.
- Calibrate width, gain and pedestal from isolated pulses. Inspect simulation-trained error bands and ambiguity scores.
- Simulate additional pulse shapes, noise, ringing and ADC clipping. Compare recovery on paired synthetic doublets with reproducible benchmarks and illustrated examples.
- Export fixed-latency SystemVerilog with configurable pulse width, streaming testbenches and precision controls. Hardware timing and independent experimental accuracy remain unverified.

## 0.8.0

- Add the experimental `DeepPeak.detectors.Compact` detector with quantized weights, calibrated confidence scores and CPU inference without TensorFlow.
- Support optional sparse deconvolution for overlapping pulses and amplitude scaling for physical traces.
- Add training, model selection, calibration and transfer scripts with held-out simulation results and a model card.

## 0.7.0

- Measure event times, observed voltages and detector estimates with the experimental trace and event APIs.
- Simulate labelled pulse trains with physical units and compare detectors against known arrivals.
- Ship six pretrained detectors with model cards and add benchmarks for overlapping pulses.
- Organize the documentation by workflow and add a searchable example gallery and light and dark Doublet illustrations.

### Added

- Reproducible scientific benchmark datasets, metrics, calibration, and uncertainty helpers.
- Separate fast and ML test lanes with an 80% coverage target.
- Task-oriented guides, model-card guidance, API stability policy, and maintained tutorial.

### Changed

- TensorFlow is optional and neural APIs load lazily.
- Public analyzer names and configuration objects use the canonical API introduced in 0.2.

### Removed

- Compatibility adapters, legacy analyzer aliases, combined dilution-series arguments, and legacy notebooks.

## 0.6.0

- Detect events in one trace with `detect_peaks` and inspect their sample indices, observed values, and widths.
- CSV processing steps compose. CSV peak detection returns a `DetectionResult` and treats height and prominence as separate criteria.
- Pipelines require a detector. Downstream analysis receives the trace and detection result.
- Browse examples by task, including waveform reconstruction and training on overlapping pulse pairs.

## 0.2.0

- Established Packlab-style automated versioning, tagging, and release workflows.

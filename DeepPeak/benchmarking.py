"""Reproducible, model-agnostic benchmarks for one-dimensional peak detection."""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace
import pandas as pd
from .core.types import Trace, DetectionResult
from time import perf_counter
from typing import Callable, Iterable, Mapping

import numpy as np
from numpy.typing import NDArray
from scipy.optimize import linear_sum_assignment
from scipy.signal import find_peaks
from scipy.ndimage import gaussian_filter1d
from DeepPeak.events import Detector as PulseDetector

Array = NDArray[np.float64]
Detector = Callable[[Array], Iterable[int] | NDArray[np.integer]]


@dataclass(frozen=True)
class BenchmarkCase:
    """One trace and its sample-aligned peak ground truth."""

    scenario: str
    level: float
    signal: Array
    peak_indices: NDArray[np.int64]
    peak_amplitudes: Array
    sigma: float | None = None
    trace: Trace | None = None
    acquisition: object = None


@dataclass(frozen=True)
class DetectionMetrics:
    """Aggregate metrics for one method and benchmark condition."""

    method: str
    scenario: str
    level: float
    precision: float
    recall: float
    timing_error: float
    count_error: float
    amplitude_error: float
    throughput: float
    calibration_error: float = float("nan")
    uncertainty_coverage: float = float("nan")

    amplitude_ratio: float = 1.0
    f1: float = 0.0
    count_bias: float = 0.0
    recall_low: float = float("nan")
    recall_high: float = float("nan")
    false_positives_per_trace: float = 0.0
    width_error: float = float("nan")

    def to_dict(self) -> dict[str, str | float]:
        """Return a serialization-friendly representation."""

        return asdict(self)


def make_benchmark_dataset(
    *,
    scenarios: Mapping[str, Iterable[float]] | None = None,
    traces_per_level: int = 24,
    sequence_length: int = 512,
    seed: int = 1729,
) -> list[BenchmarkCase]:
    """Generate compact traces with exact, reproducible ground truth.

    The scenarios independently vary overlap, noise, baseline drift, and pulse
    shape (domain shift). Severity levels must lie in the interval [0, 1].
    """

    if traces_per_level < 1 or sequence_length < 64:
        raise ValueError("traces_per_level must be positive and length must be >= 64")
    scenarios = scenarios or {
        "overlap": (0.0, 0.5, 1.0),
        "noise": (0.0, 0.5, 1.0),
        "baseline_drift": (0.0, 0.5, 1.0),
        "domain_shift": (0.0, 0.5, 1.0),
    }
    allowed = {"overlap", "noise", "baseline_drift", "domain_shift"}
    if unknown := set(scenarios) - allowed:
        raise ValueError(f"Unknown benchmark scenarios: {sorted(unknown)}")

    rng = np.random.default_rng(seed)
    x = np.arange(sequence_length, dtype=float)
    cases: list[BenchmarkCase] = []
    for scenario, levels in scenarios.items():
        for raw_level in levels:
            level = float(raw_level)
            if not 0.0 <= level <= 1.0:
                raise ValueError("scenario levels must lie in [0, 1]")
            for _ in range(traces_per_level):
                count = min(int(rng.integers(3, 7)), sequence_length - 60)
                if scenario == "overlap":
                    spacing = int(round(36 - 25 * level))
                    count = min(count, max(1, (sequence_length - 50) // spacing))
                    maximum_start = max(31, sequence_length - spacing * count - 10)
                    start = int(rng.integers(30, maximum_start))
                    centers = start + spacing * np.arange(count)
                else:
                    centers = np.sort(rng.choice(np.arange(30, sequence_length - 30), count, replace=False))
                amplitudes = rng.uniform(0.75, 1.25, count)
                signal = np.zeros_like(x)
                for center, amplitude in zip(centers, amplitudes):
                    distance = (x - center) / 5.0
                    gaussian = np.exp(-0.5 * distance**2)
                    if scenario == "domain_shift":
                        tail = np.exp(-(x - center) / (8.0 + 10.0 * level)) * (x >= center)
                        pulse = (1.0 - level) * gaussian + level * tail
                    else:
                        pulse = gaussian
                    signal += amplitude * pulse
                noise_scale = 0.03 + (0.22 * level if scenario == "noise" else 0.0)
                signal += rng.normal(0.0, noise_scale, sequence_length)
                if scenario == "baseline_drift":
                    phase = rng.uniform(0, 2 * np.pi)
                    signal += 0.55 * level * np.sin(2 * np.pi * x / sequence_length + phase)
                cases.append(
                    BenchmarkCase(
                        scenario,
                        level,
                        signal.astype(float),
                        np.asarray(centers, dtype=np.int64),
                        np.asarray(amplitudes, dtype=float),
                        5.0 if scenario != "domain_shift" or level == 0 else None,
                    )
                )
    return cases


def classical_detector(*, threshold: float = 0.25, minimum_distance: int = 7) -> Detector:
    """Create a robust SciPy-prominence classical baseline."""

    def detect(signal: Array) -> NDArray[np.int64]:
        differences = np.diff(signal)
        noise = 1.4826 * np.median(np.abs(differences - np.median(differences))) / np.sqrt(2)
        prominence = max(float(threshold), 4.0 * float(noise))
        peaks, _ = find_peaks(signal, prominence=prominence, distance=minimum_distance)
        return peaks.astype(np.int64)

    return detect


def _match_peaks(truth: NDArray[np.int64], predicted: NDArray[np.int64], tolerance: int):
    if truth.size == 0 or predicted.size == 0:
        return np.array([], dtype=int), np.array([], dtype=int)
    distances = np.abs(truth[:, None] - predicted[None, :])
    # Losing one valid match costs more than every valid distance combined.
    penalty = (min(distances.shape) + 1) * (tolerance + 1)
    truth_rows, predicted_columns = linear_sum_assignment(np.where(distances <= tolerance, distances, penalty))
    accepted = distances[truth_rows, predicted_columns] <= tolerance
    return truth_rows[accepted], predicted_columns[accepted]


def expected_calibration_error(probabilities: Array, outcomes: Array, *, bins: int = 10) -> float:
    """Compute weighted expected calibration error for binary predictions."""

    probabilities = np.asarray(probabilities, dtype=float).ravel()
    outcomes = np.asarray(outcomes, dtype=float).ravel()
    if probabilities.shape != outcomes.shape or probabilities.size == 0:
        raise ValueError("probabilities and outcomes must be non-empty and aligned")
    if bins < 1 or np.any((probabilities < 0) | (probabilities > 1)):
        raise ValueError("bins must be positive and probabilities must lie in [0, 1]")
    edges = np.linspace(0.0, 1.0, bins + 1)
    indices = np.minimum(np.digitize(probabilities, edges[1:-1]), bins - 1)
    error = 0.0
    for index in range(bins):
        selected = indices == index
        if np.any(selected):
            error += np.mean(selected) * abs(np.mean(probabilities[selected]) - np.mean(outcomes[selected]))
    return float(error)


def evaluate_detector(
    method: str,
    detector: Detector | PulseDetector,
    cases: Iterable[BenchmarkCase],
    *,
    tolerance: int = 5,
) -> list[DetectionMetrics]:
    """Evaluate a detector and aggregate scores by scenario severity."""

    if not np.isfinite(tolerance) or tolerance < 0:
        raise ValueError("Nonnegative finite tolerance required.")
    grouped: dict[tuple[str, float], list[BenchmarkCase]] = {}
    for case in cases:
        grouped.setdefault((case.scenario, case.level), []).append(case)
    output = []
    for (scenario, level), group in grouped.items():
        true_positives = false_positives = false_negatives = 0
        timing_errors: list[float] = []
        amplitude_errors: list[float] = []
        count_errors: list[float] = []
        counts, widths, covered = [], [], []
        start = perf_counter()
        for case in group:
            events = detector.detect(case.trace if case.trace is not None else case.signal) if hasattr(detector, "detect") else None
            if isinstance(events, DetectionResult):
                predicted = events.peak_indices
                events = None
            else:
                predicted = events.positions if events is not None else np.asarray(list(detector(case.signal)))
            if predicted.ndim != 1 or not np.isfinite(predicted).all() or np.any((predicted < 0) | (predicted > len(case.signal) - 1)):
                raise ValueError("Expected finite in-range event locations.")
            if events is None and np.any(predicted != np.floor(predicted)):
                raise ValueError("Index detectors must return integer locations.")
            truth_rows, predicted_columns = _match_peaks(case.peak_indices, predicted, tolerance)
            matches = truth_rows.size
            counts.append((matches, len(case.peak_indices)))
            true_positives += matches
            false_positives += predicted.size - matches
            false_negatives += case.peak_indices.size - matches
            count_errors.append(abs(predicted.size - case.peak_indices.size))
            if matches:
                timing_errors.extend(abs(case.peak_indices[truth_rows] - predicted[predicted_columns]))
                if events is None:
                    measured = case.signal[predicted[predicted_columns].astype(int)]
                else:
                    measured = events.heights[predicted_columns]
                    if case.sigma is not None:
                        widths.extend(abs(events.widths[predicted_columns] - (case.sigma if np.ndim(case.sigma) == 0 else case.sigma[truth_rows])))
                    scales = events.scales[predicted_columns]
                    valid = np.isfinite(scales)
                    covered.extend(abs(measured - case.peak_amplitudes[truth_rows])[valid] <= 1.96 * scales[valid])
                amplitude_errors.extend(abs(measured - case.peak_amplitudes[truth_rows]))
        elapsed = max(perf_counter() - start, np.finfo(float).eps)
        # Resample whole traces so events within a trace remain dependent.
        clusters = {}
        for index, case in enumerate(group):
            key = ("trace", index) if case.acquisition is None else ("acquisition", case.acquisition)
            clusters[key] = np.add(clusters.get(key, (0, 0)), counts[index])
        counts = list(clusters.values())
        draws = np.random.default_rng(1729).integers(len(counts), size=(1000, len(counts)))
        totals = np.asarray(counts)[draws].sum(axis=1)
        low, high = np.quantile(totals[:, 0] / np.maximum(totals[:, 1], 1), [0.025, 0.975])
        output.append(
            DetectionMetrics(
                method,
                scenario,
                level,
                true_positives / max(true_positives + false_positives, 1),
                true_positives / max(true_positives + false_negatives, 1),
                float(np.mean(timing_errors)) if timing_errors else float("nan"),
                float(np.mean(count_errors)),
                float(np.mean(amplitude_errors)) if amplitude_errors else float("nan"),
                len(group) / elapsed,
                f1=2 * true_positives / max(1, 2 * true_positives + false_negatives + false_positives),
                count_bias=(false_positives - false_negatives) / len(group),
                recall_low=float(low),
                recall_high=float(high),
                false_positives_per_trace=false_positives / len(group),
                width_error=float(np.mean(widths)) if widths else float("nan"),
                uncertainty_coverage=float(np.mean(covered)) if covered else float("nan"),
            )
        )
    return output


def bootstrap_interval(
    values: Iterable[float],
    *,
    confidence: float = 0.95,
    samples: int = 2000,
    seed: int = 1729,
) -> tuple[float, float]:
    """Return a deterministic percentile bootstrap interval for the mean."""

    values = np.asarray(list(values), dtype=float)
    if values.size == 0 or samples < 1 or not 0.0 < confidence < 1.0:
        raise ValueError("values/samples must be non-empty and confidence must lie in (0, 1)")
    rng = np.random.default_rng(seed)
    means = np.mean(rng.choice(values, size=(samples, values.size), replace=True), axis=1)
    alpha = (1.0 - confidence) / 2.0
    low, high = np.quantile(means, [alpha, 1.0 - alpha])
    return float(low), float(high)


def matched_filter(signal):
    """Locate sigma-five Gaussian pulses with a Gaussian matched filter."""
    return find_peaks(gaussian_filter1d(signal, 5.0), prominence=0.2, distance=7)[0]


class BenchmarkReport(list):
    """Iterable condition metrics with tabular export and comparison plots."""

    def to_dataframe(self):
        """Return a row per detector, scenario and level."""
        return pd.DataFrame([row.to_dict() for row in self])

    def summary(self):
        """Return equally weighted condition means by detector."""
        return self.to_dataframe().groupby("method")[["precision", "recall", "f1", "timing_error", "amplitude_error", "count_bias"]].mean()

    @property
    def plot(self):
        """Access comparative figures."""
        from .views import ReportPlots

        return ReportPlots(self)

    def to_csv(self, path):
        """Write the full report without a row index."""
        self.to_dataframe().to_csv(path, index=False)


@dataclass
class Benchmark:
    """Compare event detectors or run a paired waveform resolution study.

    Parameters
    ----------
    detectors, dataset : mapping, Dataset
        Named event detectors and acquisition-grouped labelled traces.
    models : sequence, optional
        Alternative waveform experiment with distinct model types. Uses
        unit reference amplitude, zero pedestal and normalized doublets.
    separation, pulse_width : sequence
        Gaps and true Gaussian standard deviations in samples.
    snr, amplitude_ratio : sequence
        Reference-to-noise ratios in dB and smaller/larger height ratios.
    interpolate : bool
        Apply three-sample parabolic readout in the waveform sweep.
    calibrated : bool
        Supply true widths, otherwise use the models' configured sample widths.
    trials, seed : int
        Independent doublets per condition and random seed.
    tolerance : float
        Matching tolerance in samples, default 2 for waveforms, 5 for events.
        Dataset evaluation also accepts time quantities.
    """

    detectors: Mapping[str, Detector | PulseDetector] | None = None
    dataset: object = None
    tolerance: object = None
    models: object = None
    separation: tuple = (4, 6, 8, 10, 14)
    snr: tuple = (29.11863911299449,)
    amplitude_ratio: tuple = (0.7,)
    pulse_width: tuple = (4, 5, 6)
    trials: int = 100
    seed: int = 583215
    calibrated: bool = True
    interpolate: bool = True
    instrument: object = None

    def __post_init__(self):
        if self.tolerance is None:
            self.tolerance = 2 if self.models is not None else 5.0

    def run(self):
        """Return matched-event metrics or a waveform resolution report."""
        from .simulation import Dataset

        if self.models is not None:
            from .resolution import sweep

            if self.detectors is not None or self.dataset is not None:
                raise ValueError("Choose either models or detectors and dataset.")
            if self.instrument is not None:
                from .instrument_benchmark import compare_instrument

                return compare_instrument(benchmark=self)
            return sweep(benchmark=self)
        if self.detectors is None or self.dataset is None:
            raise ValueError("Provide models or detectors with a dataset.")
        cases = self.dataset
        tolerance = self.tolerance
        if isinstance(cases, Dataset):
            if cases.events is None:
                raise ValueError("Benchmark requires individual event ground truth.")
            tolerance = cases[0].samples(tolerance)
            cases = [BenchmarkCase("dataset", 0.0, trace.signal, truth.positions, truth.heights, truth.widths, trace, group) for trace, truth, group in zip(cases, cases.events, cases.acquisition)]
        if hasattr(tolerance, "units"):
            raise ValueError("Physical tolerance requires a sampled Dataset.")
        return BenchmarkReport(row for name, detector in self.detectors.items() for row in evaluate_detector(name, detector, cases, tolerance=tolerance))

    def sweep(self, *, snr_db, relative_separation, amplitude_ratio, repetitions=24, seed=404):
        """Compare synthetic sigma-five doublets with peak SNR in dB and relative heights."""
        from .simulation import Dataset

        rng = np.random.default_rng(seed)
        report = BenchmarkReport()
        if repetitions < 1:
            raise ValueError("Positive repetition count required.")
        for ratio in amplitude_ratio:
            cases = []
            for snr in snr_db:
                for separation in relative_separation:
                    if not np.isfinite([ratio, snr, separation]).all() or ratio <= 0 or not 0 < separation <= 12:
                        raise ValueError("Positive ratio and separation up to 12 sigma required.")
                    for _ in range(repetitions):
                        centers = rng.integers(25, 40) + np.array([0.0, 5 * separation])
                        heights = np.array([1.0, ratio])
                        clean = np.exp(-0.5 * ((np.arange(128) - centers[:, None]) / 5) ** 2).T @ heights
                        values = clean + rng.normal(0, 10 ** (-snr / 20), 128)
                        trace = (
                            Trace(
                                signal=values,
                                sampling_rate=self.dataset.sampling_rate,
                                metadata=self.dataset.metadata,
                            )
                            if isinstance(self.dataset, Dataset)
                            else None
                        )
                        cases.append(BenchmarkCase(str(snr), separation, values, centers, heights, 5.0, trace))
            tolerance = self.dataset[0].samples(self.tolerance) if isinstance(self.dataset, Dataset) else self.tolerance
            rows = Benchmark(self.detectors, cases, tolerance).run()
            report.extend(replace(row, amplitude_ratio=ratio) for row in rows)
        return report

    @classmethod
    def resolution(cls, *, detectors, traces: int = 24, seed: int = 404):
        """Generate equal-height Gaussian doublets at five separations and five SNRs."""
        rng = np.random.default_rng(seed)
        cases = []
        if traces < 1:
            raise ValueError("At least one trace required.")
        for snr in (0, 5, 10, 20, 30):
            for spacing in (2, 5, 10, 15, 20):
                for _ in range(traces):
                    centers = rng.integers(40, 70) + np.array([0, spacing])
                    clean = np.exp(-0.5 * ((np.arange(128) - centers[:, None]) / 5) ** 2).sum(axis=0)
                    signal = clean + rng.normal(0, 10 ** (-snr / 20), 128)
                    cases.append(BenchmarkCase(str(snr), spacing / 5, signal, centers, np.ones(2), 5.0))
        return cls(detectors=detectors, dataset=cases, tolerance=2)

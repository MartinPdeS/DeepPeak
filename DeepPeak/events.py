"""Event tables, bounded-context inference and constrained local pulse fitting."""

from dataclasses import dataclass, replace, field
from TypedUnit import ureg
from .core.types import Trace
from .arrivals import Poisson
from .core.acquisition import magnitude
from pathlib import Path
import json
import numpy as np
import pandas as pd
from scipy.optimize import least_squares, nnls
from scipy.signal import find_peaks
from scipy.ndimage import minimum_filter1d

__all__ = ["Events", "Detector", "HybridDetector", "Poisson"]


def _pulse(*, distance, sigma, kernel):
    """Evaluate the same unit-height pulse during fitting and reconstruction."""
    if kernel is None:
        return np.exp(-0.5 * (distance / sigma) ** 2)
    return np.interp(distance, np.arange(len(kernel)) - len(kernel) // 2, kernel, left=0, right=0)


@dataclass(frozen=True)
class Events:
    """Aligned event arrays, with positions and Gaussian standard deviations in samples.

    Heights and their scale estimates use input units. Scores are uncalibrated.
    A flagged fit has unreliable parameter separation.
    """

    positions: np.ndarray
    amplitudes: np.ndarray
    widths: np.ndarray
    confidence: np.ndarray
    uncertainty: np.ndarray
    ambiguous: np.ndarray
    baseline: np.ndarray
    origin: int = 0
    kernel: np.ndarray | None = None

    trace: Trace | None = field(default=None, repr=False, compare=False)
    metadata: dict = field(default_factory=dict, repr=False)

    def __post_init__(self):
        """Check row alignment and bounds on the retained sample grid."""
        if self.positions.ndim != 1 or any(getattr(self, key).shape != self.positions.shape for key in ("amplitudes", "widths", "confidence", "uncertainty", "ambiguous")):
            raise ValueError("Expected one value per event.")
        if self.trace is not None and len(self.baseline) != self.trace.n_samples:
            raise ValueError("Baseline length does not match trace.")

        if self.trace is not None and self.trace.metadata.get("signal_unit"):
            for name in ("amplitudes", "uncertainty"):
                values = getattr(self, name)
                if not hasattr(values, "units"):
                    object.__setattr__(self, name, values * ureg.Unit(self.trace.metadata["signal_unit"]))

    def __repr__(self):
        return f"Events(count={len(self)}, ambiguous={int(self.ambiguous.sum())}, origin={self.origin})"

    @property
    def heights(self):
        """Numeric heights in the stored trace unit for numerical kernels."""
        return getattr(self.amplitudes, "magnitude", self.amplitudes)

    @property
    def scales(self):
        """Numeric height errors in the stored trace unit."""
        return getattr(self.uncertainty, "magnitude", self.uncertainty)

    def __len__(self):
        return len(self.positions)

    def __getitem__(self, selection):
        indices = np.atleast_1d(np.arange(len(self))[selection])
        metadata = self.metadata.copy()
        if "population" in metadata:
            metadata["population"] = np.asarray(metadata["population"])[indices].tolist()
        return replace(
            self,
            metadata=metadata,
            **{key: getattr(self, key)[indices] for key in ("positions", "amplitudes", "widths", "confidence", "uncertainty", "ambiguous")},
        )

    @property
    def count(self):
        """Return the number of detected events."""
        return len(self)

    @property
    def indices(self):
        """Return absolute nearest sample indices."""
        return np.rint(self.positions).astype(int)

    @property
    def scores(self):
        """Return uncalibrated detector scores, NaN where unavailable."""
        return self.confidence

    @property
    def amplitude_uncertainties(self):
        """Return conditional amplitude scale estimates."""
        return self.uncertainty

    @property
    def is_ambiguous(self):
        """Flag unreliable parameter fits."""
        return self.ambiguous

    @property
    def observed_values(self):
        """Return actual observations at the nearest samples."""
        if self.trace is None:
            raise ValueError("Observed values require an attached trace.")
        return self.trace.values[self.indices - self.origin]

    @property
    def times(self):
        """Interpolate fractional positions on the physical time axis."""
        if self.trace is None:
            return self.positions
        if self.trace.x_values is None:
            return self.positions * self.trace.sampling_interval
        values = np.interp(self.positions - self.origin, np.arange(self.trace.n_samples), self.trace.x_values)
        return values * ureg.second if self.trace.metadata.get("time_unit") == "s" else values

    @property
    def interarrival_times(self):
        """Return consecutive time differences."""
        return np.diff(self.times)

    @property
    def count_rate(self):
        """Return the number of events per recording duration."""
        if self.trace is None:
            raise ValueError("Count rate requires a trace.")
        return len(self) / self.trace.duration

    @property
    def areas(self):
        """Integrate fitted components over full support in amplitude times coordinate units."""
        integral = np.sqrt(2 * np.pi) * self.widths if self.kernel is None else self.kernel.sum()
        return integral * self.amplitudes * (self.trace.sampling_interval if self.trace is not None else 1)

    def statistics(self):
        """Summarize count, rate and mean fitted height."""
        return dict(
            count=len(self),
            count_rate=self.count_rate,
            mean_amplitude=self.amplitudes.mean() if len(self) else np.nan,
        )

    def filter(self, *, minimum_amplitude=None, minimum_score=None, exclude_ambiguous=False):
        """Select events without altering the source table."""
        keep = np.ones(len(self), dtype=bool)
        if minimum_amplitude is not None:
            unit = self.trace.metadata.get("signal_unit") if self.trace is not None else None
            keep &= self.heights >= magnitude(minimum_amplitude, unit=unit)
        if minimum_score is not None:
            keep &= self.scores >= minimum_score
        if exclude_ambiguous:
            keep &= ~self.ambiguous
        return self[keep]

    @property
    def peak_indices(self):
        """Return nearest sample indices for existing analysis code."""
        return self.indices

    peaks = peak_indices
    peak_count = count
    peak_values = observed_values
    width_samples = property(lambda self: self.widths, doc="Gaussian sigma in samples.")
    detection_kwargs = property(lambda self: self.metadata, doc="Detection settings.")

    @property
    def properties(self):
        """Return measurements used by existing analysis code."""
        return dict(peak_values=self.observed_values, width_samples=self.widths)

    def to_dataframe(self):
        """Return aligned event columns. Times are seconds for physical traces."""
        frame = pd.DataFrame(
            dict(
                positions=self.positions,
                amplitudes=self.heights,
                widths=self.widths,
                confidence=self.scores,
                uncertainty=self.scales,
                ambiguous=self.ambiguous,
            )
        )
        if "population" in self.metadata:
            frame["population"] = self.metadata["population"]
        frame["indices"] = self.indices
        if self.trace is not None:
            frame["times"] = getattr(self.times, "magnitude", self.times)
            frame["observed_values"] = self.trace.signal[self.indices - self.origin]
            frame.attrs.update(self.trace.metadata)
        return frame

    def to_dict(self):
        """Return event columns as lists."""
        return self.to_dataframe().to_dict(orient="list")

    def save(self, path):
        """Store event parameters and the optional source trace without pickle."""
        with Path(path).open("wb") as stream:
            np.savez_compressed(
                stream,
                positions=self.positions,
                amplitudes=self.heights,
                widths=self.widths,
                confidence=self.confidence,
                uncertainty=self.scales,
                ambiguous=self.ambiguous,
                baseline=self.baseline,
                origin=self.origin,
                kernel=[] if self.kernel is None else self.kernel,
                trace=json.dumps(None if self.trace is None else self.trace.to_dict()),
                metadata=json.dumps(self.metadata),
            )

    @classmethod
    def load(cls, path):
        """Restore the event table and its time and amplitude units."""
        with np.load(path, allow_pickle=False) as data:
            trace = json.loads(data["trace"].item())
            return cls(
                **{
                    name: data[name]
                    for name in (
                        "positions",
                        "amplitudes",
                        "widths",
                        "confidence",
                        "uncertainty",
                        "ambiguous",
                        "baseline",
                    )
                },
                origin=int(data["origin"]),
                kernel=data["kernel"] if data["kernel"].size else None,
                trace=None if trace is None else Trace.from_dict(trace),
                metadata=json.loads(data["metadata"].item()),
            )

    def to_csv(self, path):
        """Write event columns to CSV."""
        self.to_dataframe().to_csv(path, index=False)

    def to_parquet(self, path):
        """Write event columns to Parquet."""
        self.to_dataframe().to_parquet(path, index=False)

    def residuals(self):
        """Return observed minus reconstructed samples."""
        if self.trace is None:
            raise ValueError("Residuals require an attached trace.")
        return self.trace.signal - self.reconstruct()

    @property
    def plot(self):
        """Return a callable interface for event plots."""
        from .views import EventPlots

        return EventPlots(self)

    def reconstruct(self):
        """Return the pulse reconstruction on the original sample grid."""
        result = self.baseline.copy()
        for center, height, width in zip(self.positions - self.origin, self.heights, self.widths):
            span = 7 * width if self.kernel is None else len(self.kernel) // 2
            left = max(0, int(center - span))
            right = min(len(result), int(center + span) + 1)
            result[left:right] += height * _pulse(distance=np.arange(left, right) - center, sigma=width, kernel=self.kernel)
        return result


class Detector:
    """Localize positive pulses with prominence or a trained DeepPeakNet."""

    def __init__(self, *, model=None, threshold: float = 0.25, sigma: float = 5.0):
        """Set minimum prominence in input units or minimum neural score, and sigma in samples."""
        if not np.isfinite([sigma, threshold]).all() or sigma <= 0 or threshold < 0:
            raise ValueError("Invalid sigma or threshold.")
        self.model, self.threshold, self.sigma = model, threshold, sigma

    @classmethod
    def from_pretrained(cls, name: str = "deeppeak-general", *, threshold: float = 0.4):
        """Load a packaged synthetic detector by name."""
        if name not in {
            "deeppeak-general",
            "deeppeak-overlap",
            "deeppeak-low-snr",
            "deeppeak-lite",
            "deeppeak-flow",
            "deeppeak-photon",
        }:
            raise ValueError("Unknown detector.")
        from tensorflow import keras

        path = Path(__file__).parent / "weights" / f"{name}.keras"
        return cls(model=keras.models.load_model(path, compile=False), threshold=threshold)

    @property
    def config(self):
        """Return detector construction parameters excluding network weights."""
        return {key: value for key, value in vars(self).items() if key != "model"}

    def detect(self, signal):
        """Return events for one finite real trace of shape (samples,)."""
        from .simulation import Dataset

        if isinstance(signal, Dataset):
            return signal.detect(self)
        trace = signal if isinstance(signal, Trace) else Trace(signal=signal)
        if not trace.n_samples or not np.isfinite(trace.signal).all():
            raise ValueError("A nonempty finite trace is required.")
        result = self._detect_trace(trace)
        return replace(result, trace=trace, metadata={**result.metadata, "detector": type(self).__name__})

    def _detect_trace(self, trace):
        """Apply the shared numerical batch kernel to one trace."""
        return self._infer(signals=trace.signal[None, :])[0]

    def detect_batch(self, *, signals):
        """Infer traces in input order with aligned source metadata."""
        if type(self) is Detector and isinstance(signals, np.ndarray):
            return [replace(events, trace=Trace(signal=row)) for row, events in zip(signals, self._infer(signals=signals))]
        return [self.detect(row) for row in signals]

    def _infer(self, *, signals):
        """Run vectorized numerical inference for an array of traces."""
        signals = np.asarray(signals)
        if signals.ndim != 2 or min(signals.shape) < 1 or not np.isrealobj(signals) or not np.isfinite(signals).all():
            raise ValueError("Expected finite real traces.")
        signals = signals.astype(float, copy=False)
        if self.model is not None:
            from DeepPeak.multitask import decode

            channels = [np.asarray(value, dtype=float) for value in decode(raw=self.model(signals[..., None], training=False))]
        output = []
        for row, signal in enumerate(signals):
            if self.model is None:
                indices = find_peaks(signal, prominence=self.threshold, wlen=2 * int(np.ceil(6 * self.sigma)) + 1)[0]

                baseline = minimum_filter1d(signal, size=2 * int(np.ceil(5 * self.sigma)) + 1)
                missing = np.full(indices.size, np.nan)
                output.append(
                    Events(
                        indices.astype(float),
                        signal[indices] - baseline[indices],
                        np.full(indices.size, self.sigma),
                        missing,
                        missing,
                        np.zeros(indices.size, bool),
                        baseline,
                    )
                )
            else:
                score, offset, height, width, baseline, scale = [value[row] for value in channels]
                indices = find_peaks(score, height=self.threshold)[0]
                output.append(
                    Events(
                        indices + offset[indices],
                        height[indices],
                        width[indices],
                        score[indices],
                        scale[indices],
                        np.zeros(indices.size, bool),
                        baseline,
                    )
                )
        return output

    def stream(self, *, source, chunk_size: int = 100000, dtype="<f4", context: int = 128):
        """Yield event tables for arrays or headerless binary files, each event owned by one chunk.

        Positions are absolute sample offsets. Increase context for wide pulses
        or long blended groups. Reconstruction at a cut omits neighbouring events.
        """
        if chunk_size < 1 or context < 1:
            raise ValueError("Positive chunk size and context required.")
        source_trace = source if isinstance(source, Trace) else None
        if source_trace is not None:
            source = source.signal
        data = np.memmap(source, mode="r", dtype=dtype) if isinstance(source, (str, Path)) else np.asarray(source)
        if data.ndim != 1:
            raise ValueError("Expected a single trace.")
        for start in range(0, len(data), chunk_size):
            end = min(start + chunk_size, len(data))
            left = max(start - context, 0)
            section = slice(left, end + context)
            window = data[section]
            if source_trace is not None:
                window = replace(
                    source_trace,
                    signal=window,
                    x_values=None if source_trace.x_values is None else source_trace.x_values[section],
                )
            events = self.detect(window)
            positions = events.positions + left
            keep = (np.rint(positions) >= start) & (np.rint(positions) < end)
            yield Events(
                positions[keep],
                events.amplitudes[keep],
                events.widths[keep],
                events.confidence[keep],
                events.uncertainty[keep],
                events.ambiguous[keep],
                events.baseline[start - left : end - left],
                start,
                events.kernel,
                trace=replace(
                    events.trace,
                    signal=data[start:end],
                    x_values=None if source_trace is None or source_trace.x_values is None else source_trace.x_values[start:end],
                ),
                metadata=events.metadata,
            )

    def write_parquet(self, *, source, destination, **kwargs):
        """Stream event row groups to a new Parquet file with optional PyArrow."""
        import pyarrow as pa
        import pyarrow.parquet as pq
        from contextlib import ExitStack

        with ExitStack() as stack:
            stream = stack.enter_context(Path(destination).open("xb"))
            writer = None
            for batch in self.stream(source=source, **kwargs):
                table = pa.Table.from_pandas(batch.to_dataframe(), preserve_index=False)
                if writer is None:
                    writer = stack.enter_context(pq.ParquetWriter(stream, table.schema))
                writer.write_table(table)

    def write_csv(self, *, source, destination, **kwargs):
        """Write batches incrementally to a new CSV file without replacing existing data."""
        with Path(destination).open("x") as stream:
            for index, batch in enumerate(self.stream(source=source, **kwargs)):
                batch.to_dataframe().to_csv(stream, header=index == 0, index=False)


class HybridDetector(Detector):
    """Refine candidate locations and nonnegative heights with a Gaussian or sampled pulse."""

    def __init__(self, *, locator: Detector, sigma: float = 5.0, radius: float = 2.0, kernel=None):
        """Constrain each center to move by at most radius samples."""
        super().__init__(sigma=sigma)
        if not np.isfinite(radius) or radius <= 0:
            raise ValueError("Positive refinement radius required.")
        self.locator, self.radius = locator, radius
        self.kernel = None
        if kernel is not None:
            kernel = np.asarray(kernel, dtype=float)
            if kernel.ndim != 1 or len(kernel) < 3 or len(kernel) % 2 == 0 or not np.isfinite(kernel).all() or kernel[len(kernel) // 2] <= 0:
                raise ValueError("Expected a finite odd kernel with positive center.")
            self.kernel = kernel / kernel[len(kernel) // 2]

    @classmethod
    def from_pretrained(cls, name: str = "deeppeak-general", *, threshold: float = 0.4, **kwargs):
        """Use a shipped locator and refine using the specified pulse model."""
        return cls(locator=Detector.from_pretrained(name, threshold=threshold), **kwargs)

    def _detect_trace(self, trace):
        """Find candidates and refine at the original resolution."""
        events = self.locator.detect(trace)
        return self.refine(signal=trace.signal, positions=events.positions, scores=events.confidence)

    def refine(self, *, signal, positions, scores=None):
        """Jointly fit nearby peaks against a constant local baseline.

        Returns
        -------
        Events
            Conditional linearized standard errors assume independent residuals
            and known sigma. Ill-conditioned groups are flagged.
        """
        signal = np.asarray(signal, dtype=float)
        centers = np.asarray(positions, dtype=float).copy()
        if signal.ndim != 1 or not signal.size or centers.ndim != 1 or not np.isfinite(signal).all() or not np.isfinite(centers).all() or np.any(np.diff(centers) < 0) or np.any((centers < 0) | (centers > len(signal) - 1)):
            raise ValueError("Expected finite signal and ordered in-range centers.")
        confidence = np.full_like(centers, np.nan) if scores is None else np.array(scores, dtype=float, copy=True)
        if confidence.shape != centers.shape:
            raise ValueError("One score per center required.")
        span = 5 * self.sigma if self.kernel is None else len(self.kernel) // 2 + self.radius
        heights = np.zeros_like(centers)
        errors = np.full_like(centers, np.nan)
        flags = np.zeros(len(centers), bool)
        baseline = np.full_like(signal, np.median(signal))
        groups = np.split(np.arange(len(centers)), np.flatnonzero(np.diff(centers) > 2 * span) + 1)
        for group in groups:
            if not group.size:
                continue
            initial = centers[group]
            left = max(0, int(initial[0] - span))
            right = min(len(signal), int(initial[-1] + span) + 1)
            samples = np.arange(left, right)[:, None]
            observed = signal[left:right]
            count = len(group)
            if count > 64 or len(observed) <= 2 * count + 1:
                flags[group] = True
                heights[group] = np.maximum(0, np.interp(initial, samples[:, 0], observed) - baseline[left])
                continue
            background = np.percentile(observed, 10)
            kernels = _pulse(distance=samples - initial, sigma=self.sigma, kernel=self.kernel)
            guess = nnls(kernels, observed - background)[0]

            def residual(parameters):
                """Evaluate the local Gaussian mixture for the optimizer."""
                basis = _pulse(distance=samples - parameters[:count], sigma=self.sigma, kernel=self.kernel)
                return basis @ parameters[count:-1] + parameters[-1] - observed

            fit = least_squares(
                residual,
                np.r_[initial, guess, background],
                bounds=(
                    np.r_[np.maximum(0, initial - self.radius), np.zeros(count), -np.inf],
                    np.r_[np.minimum(len(signal) - 1, initial + self.radius), np.full(count + 1, np.inf)],
                ),
            )
            order = np.argsort(fit.x[:count])
            confidence[group] = confidence[group][order]
            centers[group] = fit.x[:count][order]
            heights[group] = fit.x[count:-1][order]
            baseline[left:right] = fit.x[-1]
            flags[group] = not fit.success or np.linalg.cond(fit.jac) > 1e5 or np.any(fit.active_mask) or np.any(np.diff(centers[group]) < 0.25 * self.sigma)
            if not flags[group].any():
                covariance = np.linalg.pinv(fit.jac.T @ fit.jac) * 2 * fit.cost / (len(observed) - len(fit.x))
                errors[group] = np.sqrt(np.maximum(0, np.diag(covariance)[count:-1]))[order]
        return Events(
            centers,
            heights,
            np.full_like(centers, self.sigma if self.kernel is None else np.nan),
            confidence,
            errors,
            flags,
            baseline,
            kernel=self.kernel,
            trace=Trace(signal=signal),
        )

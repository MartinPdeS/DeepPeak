"""Stable, dependency-light result and input objects.

These types deliberately contain no plotting or TensorFlow dependencies and
are the canonical data contract shared by the package's domain modules.
"""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Optional

import numpy as np
from TypedUnit import Frequency, ureg, validate_quantity
from .acquisition import Acquisition, magnitude


def _as_1d_array(value: Any, *, dtype: Any, name: str) -> np.ndarray:
    array = np.asarray(value, dtype=dtype)
    if array.ndim != 1:
        raise ValueError(f"{name} must be one-dimensional, got shape {array.shape}.")
    return array


def _jsonable(value: Any) -> Any:
    """Convert common NumPy/container values into JSON-compatible values."""

    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Mapping):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if isinstance(value, Path):
        return str(value)
    return value


@dataclass
class Trace(Acquisition):
    """A one-dimensional signal and its sampling metadata.

    Parameters
    ----------
    signal : array-like
        One-dimensional signal samples.
    dx : float, default=1.0
        Distance between adjacent samples, in the caller's units.
    filename : path-like, optional
        Source file when the trace originated from disk.
    metadata : mapping, optional
        Additional acquisition or preprocessing metadata.
    x_values : array-like, optional
        Measured coordinate of each sample in acquisition units.
    sampling_rate : float or quantity, optional
        Use frequency quantities for physical signals. Numeric signals also accept Hz as floats.
        Use values for quantities and signal for numeric processing.
    """

    signal: np.ndarray
    dx: float = 1.0
    filename: Optional[Path] = None
    metadata: dict[str, Any] = field(default_factory=dict)

    x_values: Optional[np.ndarray] = None
    sampling_rate: Frequency | float | None = field(default=None, kw_only=True)

    def coordinates(self, indices: np.ndarray) -> np.ndarray:
        """Return measured coordinates or zero-origin indices scaled by dx."""
        indices = np.asarray(indices)
        if not np.issubdtype(indices.dtype, np.integer):
            raise TypeError("indices must contain integers.")
        if np.any((indices < 0) | (indices >= self.n_samples)):
            raise IndexError("sample index outside trace.")
        return indices * self.dx if self.x_values is None else self.x_values[indices]

    def __post_init__(self) -> None:
        self.metadata = dict(self.metadata)
        if hasattr(self.signal, "to_base_units"):
            if self.sampling_rate is not None:
                validate_quantity(self.sampling_rate, unit="Hz", name="sampling_rate", registry=ureg, scalar=True, positive=True)
            quantity = self.signal.to("volt") if self.signal.check("[electric_potential]") else self.signal.to_base_units()
            self.metadata["signal_unit"] = str(quantity.units)
            self.signal = quantity.magnitude
        if self.sampling_rate is not None:
            rate = magnitude(self.sampling_rate, unit="Hz")
            if rate <= 0 or (self.dx != 1 and not np.isclose(self.dx * rate, 1)):
                raise ValueError("Supply a positive sampling rate consistent with dx.")
            self.dx = 1 / rate
            self.metadata["time_unit"] = "s"
        if not np.isrealobj(self.signal):
            raise ValueError("Expected a real signal.")
        self.signal = _as_1d_array(self.signal, dtype=float, name="signal")
        if self.x_values is not None:
            self.x_values = _as_1d_array(self.x_values, dtype=float, name="x_values")
            if self.x_values.shape != self.signal.shape:
                raise ValueError("x_values and signal must have equal length.")
        self.dx = float(self.dx)
        if not np.isfinite(self.dx) or self.dx <= 0.0:
            raise ValueError("dx must be a finite, strictly positive number.")
        if self.filename is not None:
            self.filename = Path(self.filename)
        if self.metadata.get("time_unit") == "s":
            self.sampling_rate = (1 / self.dx) * ureg.hertz
            if self.x_values is not None and not np.allclose(np.diff(self.x_values), self.dx, rtol=0.002, atol=0):
                raise ValueError("Coordinates disagree with sampling rate.")
        else:
            self.sampling_rate = None

    @property
    def n_samples(self) -> int:
        return int(self.signal.size)

    @property
    def duration(self) -> float:
        """Return the duration represented by the samples.

        Returns
        -------
        float
            Trace duration in ``dx`` units.
        """

        return self.n_samples * self.sampling_interval

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-compatible representation of the trace metadata.

        Returns
        -------
        dict
            Serialized trace fields.
        """

        return {
            "signal": self.signal.tolist(),
            "dx": self.dx,
            "x_values": _jsonable(self.x_values),
            "filename": None if self.filename is None else str(self.filename),
            "metadata": _jsonable(self.metadata),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "Trace":
        """Reconstruct a trace from :meth:`to_dict` output.

        Parameters
        ----------
        data : mapping
            Serialized trace fields.

        Returns
        -------
        Trace
            Reconstructed trace.
        """

        return cls(
            signal=data["signal"],
            x_values=data.get("x_values"),
            dx=data.get("dx", 1.0),
            filename=data.get("filename"),
            metadata=data.get("metadata", {}),
        )


@dataclass
class DetectionResult:
    """Peaks detected in a trace and the configuration used to find them.

    Parameters
    ----------
    peaks : array-like
        Detected sample indices.
    properties : mapping, optional
        Detector-specific peak properties.
    peak_count : int, optional
        Number of detected peaks.
    detection_kwargs : mapping, optional
        Detector configuration used for the result.
    threshold : float, optional
        Applied detection threshold.
    amplitudes : array-like, optional
        Recovered peak amplitudes.
    """

    peaks: np.ndarray
    properties: Mapping[str, Any] = field(default_factory=dict)
    peak_count: Optional[int] = None
    detection_kwargs: Mapping[str, Any] = field(default_factory=dict)
    threshold: Optional[float] = None
    amplitudes: Optional[np.ndarray] = None

    def __post_init__(self) -> None:
        self.peaks = _as_1d_array(self.peaks, dtype=int, name="peaks")
        if np.any(self.peaks < 0):
            raise ValueError("peaks cannot contain negative indices.")
        self.properties = dict(self.properties)
        self.detection_kwargs = dict(self.detection_kwargs)
        self.peak_count = int(self.peaks.size if self.peak_count is None else self.peak_count)
        if self.peak_count != self.peaks.size:
            raise ValueError("peak_count must match the number of peak indices.")
        if self.threshold is not None:
            self.threshold = float(self.threshold)
        if self.amplitudes is not None:
            self.amplitudes = _as_1d_array(
                self.amplitudes,
                dtype=float,
                name="amplitudes",
            )
            if self.amplitudes.size not in {0, self.peaks.size}:
                raise ValueError("amplitudes must be empty or match the number of peaks.")

    @property
    def peak_indices(self) -> np.ndarray:
        """Return detected sample indices."""
        return self.peaks

    @property
    def peak_values(self) -> np.ndarray | None:
        """Return observed signal values, when the detector measured them."""
        values = self.properties.get("peak_values")
        return None if values is None else np.asarray(values, dtype=float)

    @property
    def width_samples(self) -> np.ndarray | None:
        """Return event widths in samples, using the detector's width definition."""
        widths = self.properties.get("width_samples")
        return None if widths is None else np.asarray(widths, dtype=float)

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-compatible representation of the detection.

        Returns
        -------
        dict
            Serialized detection fields.
        """

        return {
            "peaks": self.peaks.tolist(),
            "properties": _jsonable(self.properties),
            "peak_count": self.peak_count,
            "detection_kwargs": _jsonable(self.detection_kwargs),
            "threshold": self.threshold,
            "amplitudes": None if self.amplitudes is None else self.amplitudes.tolist(),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "DetectionResult":
        """Reconstruct a detection result from serialized fields.

        Parameters
        ----------
        data : mapping
            Serialized detection fields.

        Returns
        -------
        DetectionResult
            Reconstructed detection result.
        """

        return cls(
            peaks=data.get("peaks", []),
            properties=data.get("properties", {}),
            peak_count=data.get("peak_count"),
            detection_kwargs=data.get("detection_kwargs", {}),
            threshold=data.get("threshold"),
            amplitudes=data.get("amplitudes"),
        )


@dataclass(frozen=True)
class MetricResult:
    """Named scalar or array-valued metrics with optional units and metadata.

    Parameters
    ----------
    name : str
        Metric name.
    values : object
        Scalar or array-valued metric values.
    units : str, optional
        Value units.
    metadata : mapping, optional
        Additional metric metadata.
    """

    name: str
    values: Any
    units: Optional[str] = None
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not str(self.name).strip():
            raise ValueError("name must be a non-empty string.")
        object.__setattr__(self, "name", str(self.name))
        object.__setattr__(self, "metadata", dict(self.metadata))

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-compatible representation of the metric.

        Returns
        -------
        dict
            Serialized metric fields.
        """
        values = _jsonable(self.values)
        return {
            "name": self.name,
            "values": values,
            "units": self.units,
            "metadata": _jsonable(self.metadata),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "MetricResult":
        """Reconstruct a metric result from serialized fields.

        Parameters
        ----------
        data : mapping
            Serialized metric fields.

        Returns
        -------
        MetricResult
            Reconstructed metric result.
        """

        return cls(
            name=data["name"],
            values=data.get("values"),
            units=data.get("units"),
            metadata=data.get("metadata", {}),
        )


@dataclass
class SeriesResult:
    """Container for ordered trace results and their series metadata.

    Parameters
    ----------
    records : list, optional
        Ordered result records.
    metadata : dict, optional
        Series-level metadata.
    """

    records: list[Any] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)

    def __len__(self) -> int:
        return len(self.records)

    def __iter__(self):
        return iter(self.records)

    def append(self, record: Any) -> None:
        """Append one record while preserving the ordered-series contract.

        Parameters
        ----------
        record : object
            Result record to append.
        """

        self.records.append(record)

    def to_dict(self) -> dict[str, Any]:
        serialized = [record.to_dict() if hasattr(record, "to_dict") else _jsonable(record) for record in self.records]
        return {"records": serialized, "metadata": _jsonable(self.metadata)}

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "SeriesResult":
        """Reconstruct a generic series result from serialized records.

        Parameters
        ----------
        data : mapping
            Serialized series fields.

        Returns
        -------
        SeriesResult
            Reconstructed series result.
        """

        return cls(
            records=list(data.get("records", [])),
            metadata=dict(data.get("metadata", {})),
        )

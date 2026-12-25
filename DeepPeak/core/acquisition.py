"""Physical sampling, trace I/O and non-mutating preprocessing."""

from dataclasses import replace
from pathlib import Path
import csv
import json
import numpy as np
from scipy.ndimage import median_filter
from scipy.signal import butter, sosfiltfilt
from TypedUnit import ureg, validate_quantity


def magnitude(value, *, unit):
    """Convert a scalar quantity into the requested unit, or accept a native magnitude."""
    if hasattr(value, "to"):
        if unit is None:
            raise ValueError("Physical threshold requires a trace with amplitude units.")
        value = value.to(unit).magnitude
    result = float(value)
    if not np.isfinite(result):
        raise ValueError("Expected a finite value.")
    return result


def signal_magnitude(value, *, unit, name):
    """Validate physical signal parameters and convert them to the trace unit."""
    if unit is not None:
        if name == "baseline" and not hasattr(value, "units") and np.isscalar(value) and value == 0:
            return 0.0
        validate_quantity(value, unit=unit, name=name, registry=ureg, scalar=True)
    return magnitude(value, unit=unit)


def display_scale(*, source, requested):
    """Return a multiplicative conversion and a compact label for physical axes."""
    if source is None:
        if requested is not None:
            raise ValueError("A physical display unit requires physical data.")
        return 1.0, "a.u."
    target = ureg.Unit(source if requested is None else requested)
    factor = (1 * ureg.Unit(source)).m_as(target)
    if (0 * ureg.Unit(source)).m_as(target) != 0 or not np.isfinite(factor) or factor <= 0:
        raise ValueError("Use a multiplicative display unit.")
    return float(factor), f"{target:~P}"


def time_scale(*, seconds, requested):
    """Return physical spacing and label or retain the sample index."""
    if requested is None:
        return 1.0, "Sample index"
    if seconds is None:
        raise ValueError("A physical time unit requires a sampling rate.")
    factor, label = display_scale(source="s", requested=requested)
    return seconds * factor, f"Time ({label})"


class Acquisition:
    """Sampling and preprocessing behavior for Trace."""

    def save(self, path):
        """Save sample and acquisition metadata in JSON."""
        Path(path).write_text(json.dumps(self.to_dict()))

    @classmethod
    def load(cls, path):
        """Load a saved JSON trace."""
        return cls.from_dict(json.loads(Path(path).read_text()))

    @classmethod
    def from_csv(cls, path, *, time_column=None, signal_column=None, time_unit=None, signal_unit=None):
        """Read a two-column CSV or select named columns.

        A second row of parenthesized units is optional. Bare time is in seconds.
        The time grid must be increasing and uniform within CSV rounding error.
        """
        with Path(path).open(encoding="utf-8-sig") as file:
            reader = csv.reader(file)
            names = next(reader)
            first = next(reader)
        if len(names) != 2 and (time_column is None or signal_column is None):
            raise ValueError("Select time_column and signal_column for multichannel input.")
        columns = [names.index(time_column or names[0]), names.index(signal_column or names[1])]
        header_units = all(first[i].strip().startswith("(") for i in columns)
        if header_units:
            units = [first[i].strip().strip("()") for i in columns]
            time_unit = time_unit or units[0]
            signal_unit = signal_unit or units[1]
        times, values = np.loadtxt(path, delimiter=",", skiprows=1 + int(header_units), usecols=columns, ndmin=2).T
        seconds = (times * ureg.Unit(time_unit or "s")).m_as("s")
        step = np.diff(seconds)
        if not step.size or np.any(step <= 0) or not np.allclose(step, np.median(step), rtol=0.002, atol=0):
            raise ValueError("CSV requires an increasing uniform time grid.")
        if signal_unit:
            values = values * ureg.Unit(signal_unit)
        return cls(signal=values, sampling_rate=ureg.Hz / np.median(step), x_values=seconds, filename=path)

    @property
    def values(self):
        """Sample values with original physical dimension in the storage unit."""
        unit = self.metadata.get("signal_unit")
        return self.signal * ureg.Unit(unit) if unit else self.signal

    @property
    def time(self):
        """Return sample coordinates in seconds for physical acquisitions."""
        values = self.x_values if self.x_values is not None else np.arange(self.n_samples) * self.dx
        return values * ureg.second if self.metadata.get("time_unit") == "s" else values

    @property
    def sampling_interval(self):
        """Return spacing in seconds or native coordinate units."""
        return self.dx * ureg.second if self.metadata.get("time_unit") == "s" else self.dx

    def samples(self, value):
        """Convert a duration to fractional samples, accepting bare sample counts."""
        if hasattr(value, "to"):
            if self.metadata.get("time_unit") != "s":
                raise ValueError("Set sampling_rate before specifying durations.")
            return magnitude(value, unit="second") / self.dx
        return magnitude(value, unit=None)

    def detect(self, detector):
        """Apply a detector to this trace."""
        return detector.detect(self)

    def characterize(self, **kwargs):
        """Estimate isolated pulse shape, arrival rate and noise spectrum."""
        from ..profiling import SignalCharacterizer

        if self.metadata.get("time_unit") != "s":
            raise ValueError("Characterization requires a sampling rate in Hz.")
        if "prominence" in kwargs and kwargs["prominence"] is not None:
            kwargs["prominence"] = magnitude(kwargs["prominence"], unit=self.metadata.get("signal_unit"))
        kwargs.setdefault("acquisition", str(self.filename or self.metadata.get("acquisition", "unspecified")))
        return SignalCharacterizer.from_trace(signal=self.signal, sampling_rate=1 / self.dx, **kwargs)

    def _processed(self, *, values, operation, **settings):
        """Preserve sampling metadata and append a JSON-compatible processing record."""
        history = [*self.metadata.get("history", []), dict(operation=operation, **settings)]
        metadata = {**self.metadata, "history": history}
        if operation == "normalize":
            metadata.pop("signal_unit", None)
        return replace(self, signal=values, metadata=metadata)

    def remove_baseline(self, *, window):
        """Subtract a rolling median with an odd sample count."""
        size = round(self.samples(window))
        if size < 1:
            raise ValueError("Window must span at least one sample.")
        size |= 1
        return self._processed(values=self.signal - median_filter(self.signal, size=size), operation="remove_baseline", samples=size)

    def lowpass(self, *, cutoff):
        """Apply a zero-phase fourth-order Butterworth filter below Nyquist."""
        if hasattr(cutoff, "to") and self.metadata.get("time_unit") != "s":
            raise ValueError("Set sampling_rate for a physical cutoff.")
        frequency = magnitude(cutoff, unit="Hz")
        sos = butter(4, frequency, fs=1 / self.dx, output="sos")
        return self._processed(values=sosfiltfilt(sos, self.signal), operation="lowpass", frequency=frequency)

    def normalize(self, *, method="robust"):
        """Center and scale by median and scaled MAD or mean and standard deviation."""
        if method == "robust":
            center = np.median(self.signal)
            scale = 1.4826 * np.median(abs(self.signal - center))
        elif method == "zscore":
            center, scale = self.signal.mean(), self.signal.std()
        else:
            raise ValueError("Choose robust or zscore.")
        if not scale > 0:
            raise ValueError("Cannot normalize a trace with zero scale.")
        return self._processed(
            values=(self.signal - center) / scale,
            operation="normalize",
            method=method,
            center=float(center),
            scale=float(scale),
        )

    @property
    def plot(self):
        """Return a callable waveform and diagnostic plotting interface."""
        from ..views import TracePlots

        return TracePlots(self)

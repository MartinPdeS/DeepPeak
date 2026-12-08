"""CSV trace loading and lightweight preprocessing utilities.

``CsvTrace`` is the file-oriented bridge between raw exported acquisitions and
the analysis pipeline. It intentionally stays small: load the trace, provide a
few common signal manipulations, and expose basic peak-finding helpers for
interactive inspection.
"""

from pathlib import Path
from .._plotting import figure_options
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import find_peaks
from ..core.types import DetectionResult, Trace
from ..processing import low_pass_filter
from ..utils.signal_processing import robust_sigma_from_diff


class CsvTrace:
    """Load one CSV trace exported with a two-line header.

    Parameters
    ----------
    filename:
        Path to the CSV file to load.
    n_rows:
        Optional row limit for partial loading during exploration.

    Attributes
    ----------
    x : numpy.ndarray
        Trace x-axis values after conversion to seconds.
    y_raw : numpy.ndarray
        Raw signal values loaded from the file.
    y_processed : numpy.ndarray
        Working signal used by processing helpers and plotting.
    """

    def __init__(self, filename, n_rows: int | None = None):
        self.filename = Path(filename)
        self.x, self.y_raw = self.load_csv_two_line_header(filename=filename, n_rows=n_rows)
        self.reset_processing()

    def reset_processing(self) -> None:
        """Restart processing from the original CSV samples and clear detections."""
        self.y_processed = self.y_raw.copy()
        self.detection: DetectionResult | None = None

    def to_trace(self, *, use_processed: bool = True) -> Trace:
        """Return the chosen signal with its measured time coordinates in seconds."""
        return Trace(
            signal=self.y_processed if use_processed else self.y_raw,
            dx=self.dx,
            x_values=self.x,
            filename=self.filename,
            metadata={"coordinate_unit": "s"},
        )

    @property
    def dx(self):
        """Return the sampling interval in the trace's time units.

        Returns
        -------
        float
            Difference between consecutive x-axis samples.
        """

        return self.x[1] - self.x[0]

    @property
    def delta_x(self):
        """Return the span covered by the loaded trace.

        Returns
        -------
        float
            Difference between the last and first x-axis samples.
        """

        return self.x[-1] - self.x[0]

    @property
    def sampling_rate(self):
        """Return the sampling frequency inferred from ``dx``.

        Returns
        -------
        float
            Inverse of the sampling interval.
        """

        return 1 / self.dx

    def remove_dc(self):
        """Subtract the mean value from ``y_processed`` in place.

        Returns
        -------
        None
            The processed signal is modified in place.
        """

        self.y_processed = self.y_processed - np.mean(self.y_processed)
        self.detection = None

    def load_csv_two_line_header(self, filename: str, n_rows: int | None = None):
        """Load the trace assuming the first line stores column names.

        Parameters
        ----------
        filename : str
            Path to the CSV file.
        n_rows : int, optional
            Optional row limit for partial loading.

        Returns
        -------
        x_raw : numpy.ndarray
            Time coordinates converted to seconds.
        y_raw : numpy.ndarray
            Raw signal values from channel A.
        """

        header_only = pd.read_csv(filename, nrows=2, header=None)
        col_names = [str(col).strip() for col in header_only.iloc[0]]

        unit = str(header_only.iloc[1, col_names.index("Time")]).strip().strip("()").strip()
        scales = {"s": 1.0, "ms": 1e-3, "us": 1e-6, "µs": 1e-6, "μs": 1e-6, "ns": 1e-9}
        if unit not in scales:
            raise ValueError(f"Unknown CSV time unit {unit!r}. Expected s, ms, us, µs or ns.")

        df = pd.read_csv(
            filename,
            header=None,
            skiprows=2,
            names=col_names,
            low_memory=False,
            nrows=n_rows,
        )

        y_raw = df["Channel A"].astype(str).str.replace("∞", "0", regex=False).astype(float).to_numpy()
        x_raw = df["Time"].astype(float).to_numpy()

        if not np.isfinite(y_raw).all():
            raise ValueError("CSV signal contains non-finite samples.")
        if x_raw.size < 2 or not np.isfinite(x_raw).all() or np.any(np.diff(x_raw) <= 0):
            raise ValueError("CSV trace needs at least two finite, strictly increasing time samples.")
        return x_raw * scales[unit], y_raw

    def robust_sigma_from_diff(self):
        """Estimate the noise level from first differences using a robust MAD rule.

        Returns
        -------
        float
            Robust estimate of the signal noise standard deviation.
        """

        return robust_sigma_from_diff(self.y_raw)

    def get_height_based_on_noise(self, sigma):
        """Convert a sigma multiple into an absolute amplitude threshold.

        Parameters
        ----------
        sigma : float
            Number of estimated noise standard deviations above the median.

        Returns
        -------
        float
            Absolute height threshold.
        """

        median = np.median(self.y_raw)
        mad = np.median(np.abs(self.y_raw - median))
        sigma_noise = mad * 1.4826
        return median + sigma * sigma_noise

    def low_pass_filter(self, bandlimit: int = 1000) -> None:
        """Filter the current processed signal with a cutoff in hertz."""
        if not np.allclose(np.diff(self.x), self.dx, rtol=1e-5, atol=0):
            raise ValueError("FFT filtering requires uniformly spaced samples.")
        self.y_processed = low_pass_filter(self.y_processed, bandlimit=bandlimit, sampling_rate=self.sampling_rate)
        self.detection = None

    def find_peaks(
        self,
        *,
        height: float | None = None,
        prominence: float | None = None,
        use_processed: bool = True,
        rel_height: float = 0.15,
        **criteria,
    ) -> DetectionResult:
        """Measure local maxima on the selected CSV signal.

        Parameters
        ----------
        height : float, optional
            Minimum absolute signal value.
        prominence : float, optional
            Minimum height above the surrounding baseline, in signal units.
            When both criteria are given, each peak must satisfy both.
        use_processed : bool
            Select the current processed samples or the raw acquisition.
        rel_height : float
            Fraction of the prominence below the peak at which to measure width.

        **criteria
            Additional SciPy peak selection criteria, such as distance in samples.

        Returns
        -------
        DetectionResult
            Observed values and widths in samples. Convert indices to seconds
            with the measured axis, e.g. `trace.x[result.peak_indices]`.
        """
        signal = self.y_processed if use_processed else self.y_raw
        if criteria.get("width") is None:
            criteria["width"] = (None, None)
        indices, properties = find_peaks(signal, height=height, prominence=prominence, rel_height=rel_height, **criteria)

        properties["peak_values"] = signal[indices]
        properties["width_samples"] = properties.pop("widths")
        self.detection = DetectionResult(
            peaks=indices,
            properties=properties,
            threshold=height,
            detection_kwargs={"height": height, "prominence": prominence, "rel_height": rel_height, "use_processed": use_processed, **criteria},
        )
        return self.detection

    @property
    def particle_flow(self):
        """Return the number of detected peaks per unit of trace duration.

        Returns
        -------
        float
            Detected peak count divided by the trace span.
        """

        if self.detection is None:
            raise ValueError("Call find_peaks on the current signal first.")
        return self.detection.peak_count / self.delta_x

    @figure_options
    def plot_overview(self, end_idx=100000, nbins=None):
        """Plot the signal, detected peaks, and amplitude distribution for inspection.

        Parameters
        ----------
        end_idx : int, default=100000
            Last sample index displayed in the overview.
        nbins : int, optional
            Number of histogram bins used for the amplitude distribution.

        Returns
        -------
        matplotlib.figure.Figure
            Figure containing the overview plots.
        """

        figure, axes = plt.subplots(nrows=2, ncols=1, figsize=(14, 12))

        axes[0].plot(self.x[:end_idx], self.y_raw[:end_idx], label="raw")
        if self.y_processed is not self.y_raw:
            axes[0].plot(
                self.x[:end_idx],
                self.y_processed[:end_idx],
                linestyle="--",
                label="filtered",
            )

        title = "Signal"
        if self.detection is not None:
            indices = self.detection.peak_indices
            mask = indices < end_idx
            axes[0].scatter(self.x[indices[mask]], self.detection.peak_values[mask], color="black", zorder=20, label="peaks")
            title = f"Signal and detected peaks [particle flow: {self.particle_flow}]"
        axes[0].set_title(title)
        axes[0].set_xlabel("Time (s)")
        axes[0].legend()

        axes[1].hist(self.y_raw[:end_idx], bins=nbins or "auto")
        axes[1].set_title("Distribution of signal amplitude")
        axes[1].set_xlabel("Amplitude")

        return figure

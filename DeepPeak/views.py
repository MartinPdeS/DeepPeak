"""Noninteractive plotting interfaces for traces and event measurements."""

from dataclasses import dataclass
import numpy as np
from matplotlib import pyplot as plt
from scipy.signal import welch, correlate


def line(*, x, y, xlabel, ylabel):
    """Create one labelled line figure."""
    figure, axis = plt.subplots(layout="constrained")
    axis.plot(x, y)
    axis.set(xlabel=xlabel, ylabel=ylabel)
    return figure


def histogram(*, values, label):
    """Plot finite observations in a new figure."""
    figure, axis = plt.subplots(layout="constrained")
    values = np.asarray(getattr(values, "magnitude", values))
    axis.hist(values[np.isfinite(values)], bins="auto")
    axis.set(xlabel=label, ylabel="Count")
    return figure


@dataclass
class TracePlots:
    """Time and frequency diagnostics."""

    data: object

    def __call__(self):
        values = self.data.time
        return line(
            x=getattr(values, "magnitude", values),
            y=self.data.signal,
            xlabel="Time (s)" if self.data.sampling_rate is not None else "Coordinate",
            ylabel=self.data.metadata.get("signal_unit", "Amplitude"),
        )

    def spectrum(self):
        """Plot one-sided Welch power density using the sample interval."""
        frequencies, density = welch(self.data.signal, fs=1 / self.data.dx, nperseg=min(256, self.data.n_samples))
        return line(
            x=frequencies,
            y=density,
            xlabel="Frequency (Hz)" if self.data.sampling_rate is not None else "Frequency",
            ylabel="Power density",
        )

    def distribution(self):
        """Plot the sample histogram."""
        return histogram(values=self.data.signal, label="Amplitude")

    def autocorrelation(self):
        """Plot normalized nonnegative lags."""
        centered = self.data.signal - self.data.signal.mean()
        values = correlate(centered, centered)[len(centered) - 1 :]
        return line(x=np.arange(len(values)), y=values / (values[0] or 1), xlabel="Lag (samples)", ylabel="Autocorrelation")


@dataclass
class EventPlots:
    """Inspect recovered events and residuals."""

    data: object

    def __call__(self, *, signal=None):
        """Plot fitted trace, event heights with scale estimates and residuals."""
        signal = self.data.trace.signal if signal is None else signal

        figure, axes = plt.subplots(2, sharex=True, layout="constrained")
        samples = np.arange(len(signal)) + self.data.origin
        fitted = self.data.reconstruct()
        axes[0].plot(samples, signal, label="Observed")
        axes[0].plot(samples, fitted, label="Reconstruction")
        axes[0].errorbar(
            self.data.positions,
            self.data.heights + np.interp(self.data.positions, samples, self.data.baseline),
            yerr=np.nan_to_num(self.data.scales),
            fmt=".",
            label="Components",
        )
        axes[0].legend()
        axes[1].plot(samples, signal - fitted)
        axes[1].set(xlabel="Sample", ylabel="Residual")
        return figure

    def reconstruction(self):
        """Compare fitted and observed samples."""
        return self()

    def residuals(self):
        """Plot signed residuals."""
        return line(
            x=np.arange(len(self.data.baseline)) + self.data.origin,
            y=self.data.residuals(),
            xlabel="Sample",
            ylabel="Residual",
        )

    def amplitude_distribution(self):
        """Plot recovered heights."""
        return histogram(values=self.data.amplitudes, label="Height")

    def width_distribution(self):
        """Plot Gaussian sigma in samples."""
        return histogram(values=self.data.widths, label="Sigma (samples)")

    def interarrival_distribution(self):
        """Plot consecutive time differences."""
        return histogram(values=self.data.interarrival_times, label="Interarrival interval")

    def uncertainty(self):
        """Plot finite height scale estimates."""
        return histogram(values=self.data.uncertainty, label="Height uncertainty")


@dataclass
class TrainingPlots:
    """Learning curves and held-out event overlays."""

    result: object

    def learning_curves(self):
        """Compare epoch losses."""
        figure, axis = plt.subplots(layout="constrained")
        for label, values in self.result.history.items():
            if values:
                axis.plot(np.arange(1, len(values) + 1), values, label=label)
        axis.set(xlabel="Epoch", ylabel="Loss")
        axis.legend()
        return figure

    def predictions(self, *, trace):
        """Show predicted positions on a supplied trace."""
        from .detectors import Neural

        events = Neural(model=self.result.model).detect(trace)
        figure = line(x=np.arange(trace.n_samples), y=trace.signal, xlabel="Sample", ylabel="Signal")
        figure.axes[0].scatter(events.positions, trace.signal[events.indices])
        return figure


@dataclass
class ExperimentPlots:
    """Compare recordings at measured dilutions."""

    result: object

    def _series(self, *, inverse=False):
        frame = self.result.to_dataframe()
        figure, axis = plt.subplots(layout="constrained")
        for name, group in frame.groupby("detector"):
            axis.scatter(1 / group.dilution if inverse else group.dilution, group.count_rate, label=name)
        axis.set(xlabel="Inverse dilution" if inverse else "Dilution", ylabel="Events per second")
        axis.legend()
        return figure

    def count_rate(self):
        """Show observed rates against dilution."""
        return self._series()

    def dilution_linearity(self):
        """Show observed rates against relative concentration."""
        return self._series(inverse=True)

    def _distribution(self, *, attribute):
        figure, axis = plt.subplots(layout="constrained")
        for row in self.result.records:
            values = getattr(row["events"], attribute)
            axis.hist(
                getattr(values, "magnitude", values),
                bins="auto",
                histtype="step",
                label=f"{row['detector']} {row['filename']}",
            )
        axis.set(xlabel=attribute.replace("_", " "), ylabel="Count")
        axis.legend()
        return figure

    def amplitude_distribution(self):
        """Compare event amplitude distributions."""
        return self._distribution(attribute="amplitudes")

    def interarrival_distribution(self):
        """Compare intervals in seconds."""
        return self._distribution(attribute="interarrival_times")

    def coincidence(self, *, window):
        """Plot observed fractions of consecutive intervals below an explicit time window."""
        figure, axis = plt.subplots(layout="constrained")
        for row in self.result.records:
            intervals = row["events"].interarrival_times
            if len(intervals):
                axis.scatter(row["dilution"], np.mean(intervals < window), label=row["detector"])
        axis.set(xlabel="Dilution", ylabel="Short interval fraction", ylim=(0, 1))
        if axis.collections:
            axis.legend()
        return figure


@dataclass
class ReportPlots:
    """Compare metrics without pooling unlike conditions."""

    report: object

    def _metric(self, *, name):
        figure, axis = plt.subplots(layout="constrained")
        frame = self.report.to_dataframe()
        for method, group in frame.groupby("method"):
            axis.scatter(group.scenario.astype(str) + " / " + group.level.astype(str), group[name], label=method)
        axis.set_ylabel(name.replace("_", " "))
        axis.tick_params(axis="x", rotation=65)
        axis.legend()
        return figure

    def amplitude_error(self):
        """Mean absolute error on matched events."""
        return self._metric(name="amplitude_error")

    def timing_error(self):
        """Mean absolute error in samples."""
        return self._metric(name="timing_error")

    def count_bias(self):
        """Mean signed count error per recording."""
        return self._metric(name="count_bias")

    def throughput(self):
        """Traces evaluated per second."""
        return self._metric(name="throughput")

    def precision_recall(self):
        """Plot each measured operating point."""
        figure, axis = plt.subplots(layout="constrained")
        for name, group in self.report.to_dataframe().groupby("method"):
            axis.scatter(group.recall, group.precision, label=name)
        axis.set(xlabel="Recall", ylabel="Precision")
        axis.legend()
        return figure

    def resolution_map(self, *, amplitude_ratio=None):
        """Plot F1 for each method and SNR at one amplitude ratio."""
        frame = self.report.to_dataframe()
        if amplitude_ratio is not None:
            frame = frame[np.isclose(frame.amplitude_ratio, amplitude_ratio)]
        if frame.empty or frame.amplitude_ratio.nunique() != 1:
            raise ValueError("Select one amplitude_ratio from the sweep.")
        figure, axes = plt.subplots(
            1,
            frame.method.nunique(),
            squeeze=False,
            layout="constrained",
            figsize=(4 * frame.method.nunique(), 3.5),
        )
        for axis, (name, group) in zip(axes.flat, frame.groupby("method")):
            table = group.pivot(index="scenario", columns="level", values="f1")
            table.index = table.index.astype(float)
            table = table.sort_index()
            image = axis.imshow(table, origin="lower", vmin=0, vmax=1, aspect="auto")
            axis.set(
                xticks=range(len(table.columns)),
                xticklabels=table.columns,
                yticks=range(len(table)),
                yticklabels=table.index,
                title=name,
                xlabel="Separation / sigma",
                ylabel="SNR (dB)",
            )
        figure.colorbar(image, ax=list(axes.flat), label="Event F1")
        return figure

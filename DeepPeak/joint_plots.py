"""Non-mutating measurement, uncertainty and identifiability views."""

from io import BytesIO
from pathlib import Path
import base64
import numpy as np
import matplotlib.pyplot as plt
from TypedUnit import validate_quantity, ureg
from .core.acquisition import display_scale, time_scale

INK = "#13334c"
TEAL = "#00796b"
ORANGE = "#b44716"
VIOLET = "#6347ab"


def _layout(*, title, rows, columns=1, height=6, ratios=None):
    """Create aligned scientific axes without changing global style."""
    figure, axes = plt.subplots(rows, columns, figsize=(10, height), layout="constrained", height_ratios=ratios, squeeze=False)
    figure.suptitle(title, fontsize=16, fontweight="bold", color=INK, ha="left", x=0.02)
    for axis in axes.flat:
        axis.spines[["top", "right"]].set_visible(False)
        axis.spines[["bottom", "left"]].set_color("#aac0cf")
        axis.tick_params(colors=INK)
        axis.set_axisbelow(True)
        axis.grid(axis="y", color="#dfebef", linewidth=0.8)
    return figure, axes.flatten()


def reconstruction(*, result, channel, time_unit, signal_unit):
    """Show one channel's measurements, fitted components, sharpened signal and residual."""
    if type(channel) is not int or not 0 <= channel < len(result.measured):
        raise ValueError("Choose a valid zero-based channel.")
    factor, unit = display_scale(source=result.units[channel], requested=signal_unit)
    step, label = time_scale(seconds=result.seconds_per_sample, requested=time_unit)
    figure, (top, middle, bottom) = _layout(title=f"Channel {channel + 1}   /   {len(result.times)} fitted events", rows=3, height=7, ratios=[2, 1.6, 1])
    if result.diagnostics["review"]:
        figure.suptitle("Review fit   /   inspect clipping, residuals and constraints", fontsize=16, fontweight="bold", color=ORANGE, ha="left", x=0.02)
    middle.sharex(top)
    bottom.sharex(top)
    samples = np.arange(result.output.shape[1]) * step
    top.plot(samples, factor * result.measured[channel], color="#647c8a", lw=1, marker=".", ms=3, label="Recorded")
    top.plot(samples, factor * result.reconstructed[channel], color=INK, lw=2.2, label="Joint fit")
    top.set_ylabel(f"Signal ({unit})")
    middle.plot(samples, factor * result.output[channel], color=VIOLET, lw=2, label="Rendered at 0.26 σ")
    middle.fill_between(samples, 0, factor * result.output[channel], color=VIOLET, alpha=0.1)
    for index, (time, height) in enumerate(zip(result.times, result.heights[channel])):
        component = height * np.exp(-0.5 * ((samples / step - time) / result.widths[channel]) ** 2)
        top.plot(samples, factor * (result.baseline[channel] + component), color=[TEAL, ORANGE, VIOLET, INK][index], ls="--", lw=1.6, label=f"Pulse {index + 1}")
        middle.axvline(time * step, color=INK, lw=0.8, ls=":")
    middle.set_ylabel(f"Height ({unit})")
    bottom.axhspan(-2, 2, color=TEAL, alpha=0.09, label="±2 noise SD")
    bottom.axhline(0, color=INK, lw=0.9)
    bottom.plot(samples, result.residual[channel] / result.noise[channel], color=TEAL, lw=1.1)
    bottom.set(ylabel="Residual / SD", xlabel=label, xlim=(0, samples[-1]))
    for axis in (top, middle, bottom):
        axis.legend(frameon=False, ncol=4, loc="lower left", bbox_to_anchor=(0, 1), fontsize=9, borderaxespad=0)
    return figure


def precision(*, result):
    """Compare coupling and relative height standard deviation bounds."""
    count = len(result.times)
    if not count or not np.isfinite(result.covariance).all():
        raise ValueError("Precision requires identifiable, nonempty events.")
    figure, (left, right) = _layout(title="Local precision   /   conditional on the fitted event count", rows=1, columns=2, height=max(4.5, 0.4 * len(result.covariance)))
    labels = [f"t{i + 1}" for i in range(count)] + [f"A{i + 1}·C{j + 1}" for j in range(len(result.heights)) for i in range(count)]
    correlation = result.correlation
    left.grid(False)
    image = left.imshow(correlation, cmap="RdBu", vmin=-1, vmax=1)
    left.set(xticks=range(len(labels)), yticks=range(len(labels)), yticklabels=labels, title="Parameter correlation")
    left.set_xticklabels(labels, rotation=55, ha="right")
    if len(labels) <= 9:
        for (i, j), value in np.ndenumerate(correlation):
            left.text(j, i, f"{value:.2f}", ha="center", va="center", color="white" if abs(value) > 0.58 else INK, fontsize=8)
    else:
        figure.colorbar(image, ax=left)
    levels = result.heights.ravel()
    relative = np.divide(100 * result.cramer_rao[count:], levels, out=np.full_like(levels, np.nan), where=levels > 0)
    right.barh(labels[count:], relative, color=TEAL)
    right.invert_yaxis()
    right.set(xlabel="SD / fitted height (%)", title="Cramér–Rao reference")
    return figure


def uncertainty(*, result, calibration):
    """Show count probabilities or BIC alongside conditional height intervals."""
    figure, (left, right) = _layout(title="Event count and height uncertainty", rows=1, columns=2, height=4)
    if result.count_probabilities is not None:
        left.bar(range(5), result.count_probabilities, color=TEAL)
        left.set(ylabel="Network probability", ylim=(0, 1.05))
    else:
        left.bar(range(5), result.criterion - np.nanmin(result.criterion), color=TEAL)
        left.set_ylabel("ΔBIC (smaller is better)")
    left.set(xticks=range(5), xlabel="Number of events")
    count = len(result.times)
    radii = result.cramer_rao if calibration is None else calibration.radii(result=result)
    if count:
        for i, row in enumerate(result.heights):
            x = np.arange(1, count + 1) + (i - (len(result.heights) - 1) / 2) * 0.55 / len(result.heights)
            right.errorbar(x, row / result.scale[i], yerr=radii[(i + 1) * count : (i + 2) * count] / result.scale[i], fmt=["o", "s", "^", "D"][i % 4], capsize=4, label=f"Channel {i + 1}")
        right.legend(frameon=False)
        right.set(xticks=range(1, count + 1), xlabel="Event", ylabel="Height / channel reference")
    else:
        right.text(0.5, 0.5, "No events selected", ha="center")
    right.set_title("±1 local bound SD" if calibration is None else f"{calibration.coverage:.0%} simultaneous • correct count")
    return figure


def report(*, result, path, time_unit, signal_unit):
    """Write a self-contained, offline HTML report with selectable vector figures."""
    table = result.event_table(time_unit=time_unit, signal_unit=signal_unit)
    requested = result.display_units(signal_unit=signal_unit)
    views = [(f"Channel {i + 1}", result.plot(channel=i, time_unit=time_unit, signal_unit=requested[i])) for i in range(len(result.measured))]
    views.append(("Uncertainty", result.plot_uncertainty()))
    if len(result.times) and np.isfinite(result.covariance).all():
        views.append(("Precision", result.plot_precision()))
    html = [
        '<!doctype html><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>DeepPeak | Cluster report</title>',
        "<style>body{margin:4vw auto;max-width:980px;background:#eff5f7;color:#13334c;font:16px system-ui;padding:0 12px}summary{cursor:pointer;font-weight:650;padding:16px}details,table{background:white;border:1px solid #d5e0e6;border-radius:12px;margin:12px 0;box-shadow:0 4px 12px #13334c09}img{width:98%;margin:1%}td,th{padding:10px;text-align:right}section{overflow:auto}</style><h1>DeepPeak &nbsp; / &nbsp; Cluster report</h1>",
        f"<p>Review flagged: {result.diagnostics['review']} · Flat top: {result.diagnostics['flat_top']} · Correlated residuals: {result.diagnostics['correlated']} · Converged: {result.converged} · Boundary solution: {result.boundary} · Column-normalized condition number: {result.identifiability:.3g}</p>",
        "<p>SDs are local Fisher references conditional on event count. Boundary solutions require caution.</p>",
    ]
    for i, (name, figure) in enumerate(views):
        with BytesIO() as buffer:
            figure.savefig(buffer, format="svg")
            payload = base64.b64encode(buffer.getvalue()).decode()
        plt.close(figure)
        html.append(f'<details {"open" if not i else ""}><summary>{name}</summary><img alt="{name}" src="data:image/svg+xml;base64,{payload}"></details>')
    html.extend(["<section>", table.to_html(index=False, border=0, float_format=lambda value: f"{value:.6g}"), "</section>"])
    destination = Path(path)
    destination.write_text("".join(html), encoding="utf-8")
    return destination


def inspection(*, result, start, stop, target, interactive, time_unit, signal_unit):
    """Align the direct neural output with the data, timing score and signed residual."""
    from matplotlib.widgets import RangeSlider

    size = len(result.output)
    stop = size if stop is None else stop
    if not 0 <= start < stop - 1 < size:
        raise ValueError("Select at least two samples within the trace.")
    source = result.trace.metadata.get("signal_unit")
    factor, unit = display_scale(source=source, requested=signal_unit)
    step, label = time_scale(seconds=result.trace.dx if result.trace.metadata.get("time_unit") == "s" else None, requested=time_unit)
    axis_values = np.arange(size) * step
    if target is not None:
        if source:
            validate_quantity(target, unit=source, name="target", registry=ureg, shape=(size,))
            target = target.m_as(source)
        elif hasattr(target, "units"):
            raise ValueError("Physical targets require a physical signal.")
        if np.shape(target) != (size,):
            raise ValueError("Target must match the sample grid.")
    figure, (top, middle, score, bottom) = _layout(title="Scientific   /   waveform inspection", rows=4, height=8, ratios=[1.6, 1.6, 0.8, 0.9])
    for axis in (middle, score, bottom):
        axis.sharex(top)
    top.plot(axis_values, factor * result.trace.signal, color="#728392", lw=1, marker=".", ms=2, label="Input")
    top.plot(axis_values, factor * result.heads["reconstruction"], color=INK, lw=1.8, label="Forward prediction")
    middle.plot(axis_values, factor * result.output, color=VIOLET, lw=2, label="Direct neural waveform")
    middle.fill_between(axis_values, 0, factor * result.output, color=VIOLET, alpha=0.1)
    if target is not None:
        middle.plot(axis_values, factor * np.asarray(target), color=ORANGE, ls="--", lw=1.7, label="Simulation target")
    score.plot(axis_values, result.timing, color=TEAL, label="Timing score")
    bottom.axhline(0, color=INK, lw=0.8)
    bottom.plot(axis_values, factor * (result.trace.signal - result.heads["reconstruction"]), color=ORANGE, lw=1, label="Input − prediction")
    for axis in (top, middle, score, bottom):
        axis.legend(frameon=False, loc="lower left", bbox_to_anchor=(0, 1), ncol=2, fontsize=9, borderaxespad=0)
        axis.set_ylabel("Score" if axis is score else f"Signal ({unit})")
        if axis is not bottom:
            axis.tick_params(labelbottom=False)
    bottom.set(xlabel=label, xlim=(step * start, step * (stop - 1)))
    if interactive:
        figure.get_layout_engine().set(rect=(0, 0.08, 1, 0.92))
        slider = RangeSlider(figure.add_axes([0.16, 0.025, 0.68, 0.03]), "Samples", 0, size - 1, valinit=(start, stop - 1), valstep=1, color=TEAL)

        def select(bounds):
            """Keep the viewport wider than a single sample."""
            if bounds[0] < bounds[1]:
                bottom.set_xlim(np.asarray(bounds) * step)
                figure.canvas.draw_idle()

        slider.on_changed(select)
        figure.sample_range = slider
    return figure


def tradeoff(*, result, draws, channel, signal_unit):
    """Plot paired errors against the 95% linearized Gaussian contour."""
    columns = [f"A1_C{channel + 1}", f"A2_C{channel + 1}"]
    if len(result.times) != 2 or not 0 <= channel < len(result.heights) or not set(columns) <= set(draws) or not np.isfinite(result.covariance).all():
        raise ValueError("Provide bootstrap draws with matching, identifiable doublets.")
    factor, unit = display_scale(source=result.units[channel], requested=signal_unit)
    errors = draws.loc[draws["count"] == 2, columns].to_numpy() - result.heights[channel]
    start = 2 + 2 * channel
    covariance = result.covariance[start : start + 2, start : start + 2]
    angle = np.linspace(0, 2 * np.pi, 300)
    ellipse = np.linalg.cholesky(covariance) @ np.stack([np.cos(angle), np.sin(angle)]) * np.sqrt(-2 * np.log(0.05))
    figure, (axis,) = _layout(title=f"Height errors   /   {len(errors)} of {len(draws)} refits returned two events", rows=1, height=5)
    axis.scatter(*(factor * errors.T), s=16, alpha=0.55, color=TEAL, label="Parametric bootstrap")
    axis.plot(*(factor * ellipse), color=ORANGE, lw=2, label="95% linearized Fisher ellipse")
    axis.set(xlabel=f"First height change ({unit})", ylabel=f"Second height change ({unit})", aspect="equal")
    axis.legend(frameon=False, loc="upper left", bbox_to_anchor=(1, 1))
    return figure

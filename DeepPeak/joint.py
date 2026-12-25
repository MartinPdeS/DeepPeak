"""Experimental, windowed inference for synchronized Gaussian pulse clusters."""

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
import numpy as np
from scipy.optimize import least_squares, nnls
from scipy.special import softmax
from .core.types import Trace
from TypedUnit import Frequency, ureg, validate_quantity
from .core.acquisition import magnitude, signal_magnitude, display_scale, time_scale


@lru_cache(maxsize=1)
def _weights():
    """Load immutable inference coefficients once per process."""
    with np.load(Path(__file__).parent / "weights" / "joint.npz") as data:
        return dict(data)


def _forward(*, grid, times, heights, widths):
    """Return channel waveforms and the full measurement Jacobian in storage units."""
    displacement = grid[None, :, None] - times
    basis = np.exp(-0.5 * (displacement / widths[:, None, None]) ** 2)
    channels, count = heights.shape
    derivative = basis * heights[:, None, :] * displacement / widths[:, None, None] ** 2
    amplitude = np.eye(channels)[:, None, :, None] * basis[:, :, None, :]
    return np.einsum("cnk,ck->cn", basis, heights), np.concatenate([derivative, amplitude.reshape(channels, len(grid), channels * count)], axis=-1)


@dataclass(frozen=True, kw_only=True)
class JointResult:
    """One cluster with conditional Fisher diagnostics.

    Times are sample indices. Heights have shape (channels, count) in each
    trace's storage units. Parameter order is times then channel-major heights.
    Covariance is the local inverse information at the fitted solution.
    """

    times: np.ndarray
    heights: np.ndarray
    measured: np.ndarray
    reconstructed: np.ndarray
    output: np.ndarray
    widths: np.ndarray
    baseline: np.ndarray
    scale: np.ndarray
    noise: np.ndarray
    units: tuple
    seconds_per_sample: float | None
    covariance: np.ndarray
    fisher_information: np.ndarray
    identifiability: float
    count_probabilities: np.ndarray | None
    proposal: np.ndarray | None
    converged: bool
    boundary: bool
    criterion: np.ndarray
    fixed_count: int | None
    check_count: bool

    @property
    def arrival_times(self):
        """Return fractional arrivals as TypedUnit time or unscaled sample indices."""
        return self.times if self.seconds_per_sample is None else self.times * self.seconds_per_sample * ureg.s

    def _channels(self, *, values):
        """Attach each detector's own unit, preserving normalized channels."""
        return tuple(row * ureg.Unit(unit) if unit else row for row, unit in zip(values, self.units))

    @property
    def amplitudes(self):
        """Return fitted height arrays with one physical unit per detector."""
        return self._channels(values=self.heights)

    @property
    def deconvolved(self):
        """Return sharpened waveforms in the respective channel units."""
        return self._channels(values=self.output)

    def uncertainties(self, *, calibration=None):
        """Return timing and per-channel height SD bounds or calibrated half-widths."""
        values = self.cramer_rao if calibration is None else calibration.radii(result=self)
        times = values[: len(self.times)]
        if self.seconds_per_sample is not None:
            times = times * self.seconds_per_sample * ureg.s
        return times, self._channels(values=values[len(self.times) :].reshape(self.heights.shape))

    def event_table(self, *, time_unit=None, signal_unit=None):
        """Return numeric event estimates and bounds with unit-labelled columns.

        Parameters
        ----------
        time_unit : unit or str, optional
            Desired time unit. Omit to use sample indices.
        signal_unit : unit, str or sequence, optional
            Display unit per detector, or one shared unit. Defaults to storage units.

        Returns
        -------
        pandas.DataFrame
            One row per event. SD columns are local Fisher references.
        """
        import pandas as pd

        step, label = time_scale(seconds=self.seconds_per_sample, requested=time_unit)
        height_sd = self.cramer_rao[len(self.times) :].reshape(self.heights.shape)
        data = {label: self.times * step, label + " SD": self.cramer_rao[: len(self.times)] * step}
        for channel, unit in enumerate(self.display_units(signal_unit=signal_unit)):
            factor, axis = display_scale(source=self.units[channel], requested=unit)
            name = f"Channel {channel + 1} ({axis})"
            data[name] = self.heights[channel] * factor
            data[name + " SD"] = height_sd[channel] * factor
        return pd.DataFrame(data)

    def display_units(self, *, signal_unit):
        """Broadcast a display unit or validate one unit per channel."""
        requested = signal_unit if isinstance(signal_unit, (tuple, list)) else [signal_unit] * len(self.units)
        if len(requested) != len(self.units):
            raise ValueError("Provide one display unit per detector.")
        return requested

    def bootstrap(self, *, trials=256, seed=70581):
        """Refit noisy replicas of the fitted signal.

        Parameters
        ----------
        trials : int
            Number of independent white Gaussian noise realizations.
        seed : int
            Root seed for the NumPy random generator.

        Returns
        -------
        pandas.DataFrame
            One row per draw, including count changes. Time and amplitude
            columns are missing when count changes. This samples estimator
            variability around a fitted model, not the physical posterior.
        """
        import pandas as pd

        if type(trials) is not int or trials < 1:
            raise ValueError("Use a positive integer number of trials.")
        settings = dict(sigma=self.widths, noise_std=self.noise, baseline=self.baseline, amplitude=self.scale)
        model = Reference(**settings) if self.count_probabilities is None else Joint(**settings, check_count=self.check_count)
        rng = np.random.default_rng(seed)
        records = []
        for _ in range(trials):
            signals = self.reconstructed + rng.normal(size=self.measured.shape) * self.noise[:, None]
            estimate = model.deconvolve(tuple(Trace(signal=row) for row in signals), count=self.fixed_count)
            row = dict(count=len(estimate.times), converged=estimate.converged, review=estimate.diagnostics["review"])
            if len(estimate.times) == len(self.times):
                row.update({f"t{i + 1}": t for i, t in enumerate(estimate.times)})
                row.update({f"A{i + 1}_C{c + 1}": value for (c, i), value in np.ndenumerate(estimate.heights)})
            records.append(row)
        return pd.DataFrame(records)

    def plot_tradeoff(self, *, draws, channel=0, signal_unit=None):
        """Compare bootstrapped doublet height errors with a local Fisher ellipse."""
        from .joint_plots import tradeoff

        return tradeoff(result=self, draws=draws, channel=channel, signal_unit=signal_unit)

    @property
    def cramer_rao(self):
        """Return local standard deviation bounds for the selected count."""
        return np.sqrt(np.diag(self.covariance))

    @property
    def residual(self):
        """Return measured minus reconstructed samples, including baseline correction."""
        return self.measured - self.reconstructed

    @property
    def correlation(self):
        """Return the unitless local covariance normalized to unit diagonal."""
        return self.covariance / np.outer(self.cramer_rao, self.cramer_rao)

    @property
    def diagnostics(self):
        """Flag large residuals, numerical problems and active parameter constraints.

        The 1.5 RMS ratio is a screening heuristic under the declared noise
        model. Passing the screen cannot establish the true event count.
        """
        relative = np.sqrt(np.mean(self.residual**2, axis=1)) / self.noise
        mismatch = bool(np.any(relative > 1.5))
        peak = self.measured.max(axis=1, keepdims=True)
        plateaus = np.lib.stride_tricks.sliding_window_view(self.measured == peak, 4, axis=1).all(axis=2)
        flat_top = bool(np.any(plateaus.any(axis=1) & (peak[:, 0] > self.baseline + 5 * self.noise)))
        centered = self.residual - self.residual.mean(axis=1, keepdims=True)
        power = np.sum(centered**2, axis=1)
        lag_one = np.divide(np.sum(centered[:, 1:] * centered[:, :-1], axis=1), power, out=np.zeros_like(power), where=power > 0)
        correlated = bool(np.any((abs(lag_one) > 4 / np.sqrt(self.measured.shape[1])) & (relative > 0.1)))
        return dict(residual_rms_ratio=relative, mismatch=mismatch, flat_top=flat_top, residual_lag_one=lag_one, correlated=correlated, review=bool(flat_top or correlated or mismatch or self.boundary or not self.converged or (len(self.times) and not np.isfinite(self.identifiability))))

    @property
    def events(self):
        """Return a table of time, channel heights and local SD references."""
        import pandas as pd

        count = len(self.times)
        data = dict(sample=self.times, time_sd=self.cramer_rao[:count])
        for i, row in enumerate(self.heights):
            data[f"height_{i}"] = row
            data[f"height_sd_{i}"] = self.cramer_rao[(i + 1) * count : (i + 2) * count]
        return pd.DataFrame(data)

    def report(self, *, path, time_unit=None, signal_unit=None):
        """Export expandable charts and the event table as one offline HTML file."""
        from .joint_plots import report

        return report(result=self, path=path, time_unit=time_unit, signal_unit=signal_unit)

    def plot(self, *, channel=0, time_unit=None, signal_unit=None):
        """Return measured data, fitted and sharpened signals and standardized residuals."""
        from .joint_plots import reconstruction

        return reconstruction(result=self, channel=channel, time_unit=time_unit, signal_unit=signal_unit)

    def plot_precision(self):
        """Return the local correlation matrix and channel height precision."""
        from .joint_plots import precision

        return precision(result=self)

    def plot_uncertainty(self, *, calibration=None):
        """Return channel heights with conditional uncertainty and count support."""
        from .joint_plots import uncertainty

        return uncertainty(result=self, calibration=calibration)


@dataclass(frozen=True, kw_only=True)
class Reference:
    """Gaussian maximum likelihood with nonnegative amplitudes and shared times.

    Parameters
    ----------
    noise_std, sigma, baseline, amplitude : scalar or sequence
        Known independent white noise RMS, Gaussian widths in samples,
        pedestal and reference heights. Give one value per channel or a scalar.
    sampling_rate : float, optional
        Required acquisition rate in Hz when calibrated.
    """

    noise_std: object
    sigma: object = 5.0
    baseline: object = 0.0
    amplitude: object = 1.0
    sampling_rate: Frequency | float | None = None

    @classmethod
    def from_instrument(cls, *, instrument):
        """Use known Gaussian width and independent white noise from control pulses."""
        from .waveforms import Waveform

        if instrument.calibration is None:
            raise ValueError("Supply isolated controls first.")
        model = Waveform.from_calibration(calibration=instrument.calibration, use_noise=True)
        return cls(noise_std=model.noise_std, sigma=model.sigma, amplitude=model.amplitude, baseline=model.baseline, sampling_rate=model.sampling_rate)

    def deconvolve(self, trace, *, count=None):
        """Fit one isolated cluster in one trace or a tuple of synchronized traces.

        Parameters
        ----------
        trace : Trace or sequence of Trace
            Same origin, length and sampling interval. Use quiet window edges.
        count : int, optional
            Fix zero to four events. Otherwise use BIC for Reference and the
            neural selection for Joint unless check_count is enabled.

        Returns
        -------
        JointResult
            Continuous estimates and diagnostics. Singular solutions report
            unavailable covariance. Count selection is outside the bound.
        """
        traces = (trace,) if isinstance(trace, Trace) else tuple(trace)
        if not traces or any(not isinstance(t, Trace) or t.x_values is not None or not np.isclose(t.dx, traces[0].dx, atol=0) or t.n_samples != traces[0].n_samples for t in traces):
            raise ValueError("Supply synchronized uniformly sampled Trace objects.")
        if self.sampling_rate is not None and any(t.metadata.get("signal_unit") for t in traces):
            validate_quantity(self.sampling_rate, unit="Hz", name="sampling_rate", registry=ureg, scalar=True, positive=True)
        if self.sampling_rate is not None and not np.isclose(magnitude(self.sampling_rate, unit="Hz") * traces[0].dx, 1):
            raise ValueError("Sampling rate differs from calibration.")
        if count is not None and (type(count) is not int or not 0 <= count <= 4):
            raise ValueError("Choose zero to four pulses.")
        physical_time = [t.metadata.get("time_unit") == "s" for t in traces]
        if any(physical_time) != all(physical_time) or (self.sampling_rate is not None and not all(physical_time)):
            raise ValueError("Provide a sampling rate consistently for all detectors.")
        channels = len(traces)
        units = tuple(t.metadata.get("signal_unit") for t in traces)
        measured = np.stack([t.signal for t in traces])
        grid = np.arange(measured.shape[1])
        if len(grid) < 16 or not np.isfinite(measured).all():
            raise ValueError("Provide at least 16 finite samples per channel.")
        scales = []
        for setting in (self.noise_std, self.baseline, self.amplitude, self.sigma):
            items = setting if (isinstance(setting, (tuple, list)) or np.ndim(setting)) else [setting] * channels
            if len(items) != channels:
                raise ValueError("Provide one calibration value per channel.")
            if len(scales) == 3:
                scales.append(np.array([t.samples(item) for t, item in zip(traces, items)]))
            else:
                scales.append(np.array([signal_magnitude(item, unit=unit, name=("noise_std", "baseline", "amplitude")[len(scales)]) for item, unit in zip(items, units)]))
        noise, baseline, scale, widths = scales
        if not np.isfinite(scales).all() or np.min([noise, scale, widths]) <= 0:
            raise ValueError("Use finite calibration and positive noise, widths and amplitude.")
        observed = (measured - baseline[:, None]) / noise[:, None]
        fixed_count = count
        candidates = range(5) if count is None else [count]
        probabilities = proposal = None
        if isinstance(self, Joint):
            origin = len(grid) // 2
            step = widths[0] / 5
            coordinates = origin + step * np.arange(-32, 33)
            if not np.allclose(widths, widths[0], rtol=1e-6) or step < 0.95 or coordinates[0] < 0 or coordinates[-1] > grid[-1]:
                raise ValueError("Joint requires a common sigma >=4.75 and 6.4 sigma of context on each side.")
            window = np.stack([np.interp(coordinates, grid, row) for row in observed])
            # Sum in reference units so channel-specific peaks cannot cancel by sign.
            level = noise / scale / channels
            fraction = coordinates % 1
            rms = np.linalg.norm(level) * np.sqrt(np.mean(fraction**2 + (1 - fraction) ** 2))
            if not 0.009 <= rms <= 0.068:
                raise ValueError("Pooled noise must be 0.009 to 0.068 times reference height.")
            weights = _weights()
            features = np.r_[(level @ window) @ weights["projection"], rms / 0.035 - 1]
            for i in range(4):
                features = features @ weights[f"w{i}"] + weights[f"b{i}"]
                if i < 3:
                    features = features / (1 + np.exp(np.clip(-features, -60, 60)))
            probabilities = softmax(features[:5] / weights["temperature"])
            if count is None:
                count = int(probabilities.argmax())
                candidates = sorted(set([count, max(0, count - 1), int(np.argsort(probabilities)[-2])])) if self.check_count else [count]

            if count:
                params = features[5:].reshape(4, 8)[count - 1]
                proposal = np.stack([origin + step * 6 * params[:count], params[4 : 4 + count]])
        criterion = np.full(5, np.nan)
        solutions = {}
        for size in candidates:
            if size == 0:
                criterion[0] = np.sum(observed**2)
                solutions[0] = (np.empty(0), np.empty((channels, 0)), True, False)
                continue

            def objective(parameters):
                """Return stacked residuals in independent noise units."""
                prediction, _ = _forward(grid=grid, times=parameters[:size], heights=parameters[size:].reshape(channels, size), widths=widths)
                return (prediction - observed).ravel()

            def gradient(parameters):
                """Differentiate the whitened measurement with respect to normalized parameters."""
                _, jacobian = _forward(grid=grid, times=parameters[:size], heights=parameters[size:].reshape(channels, size), widths=widths)
                return jacobian.reshape(-1, len(parameters))

            residual = observed.copy()
            greedy = []
            for _ in range(size):
                index = np.argmax(np.sum(np.maximum(residual, 0) ** 2, axis=0))
                greedy.append(index)
                residual -= np.maximum(residual[:, index, None], 0) * np.exp(-0.5 * ((grid - index) / widths[:, None]) ** 2)
            peak = np.argmax(np.sum(observed**2, axis=0))
            starts = [np.sort(greedy), peak + (np.arange(size) - (size - 1) / 2) * widths.mean() * 1.5]
            if proposal is not None and size == count:
                starts.insert(0, proposal[0])
            best = None
            for start in starts:
                initial = np.clip(start, 0, len(grid) - 1)
                basis = np.exp(-0.5 * ((grid[:, None] - initial) / widths[:, None, None]) ** 2)
                amplitudes = np.stack([nnls(matrix, row)[0] for matrix, row in zip(basis, observed)])
                fit = least_squares(objective, np.r_[initial, amplitudes.ravel()], jac=gradient, bounds=(0, np.r_[np.full(size, len(grid) - 1), np.full(channels * size, np.inf)]), max_nfev=100)
                if best is None or fit.cost < best.cost:
                    best = fit
            order = np.argsort(best.x[:size])
            solutions[size] = (best.x[:size][order], best.x[size:].reshape(channels, size)[:, order] * noise[:, None], best.success, bool(best.active_mask.any()))
            criterion[size] = 2 * best.cost + len(best.x) * np.log(measured.size)
        scores = criterion if probabilities is None else criterion - 2 * np.log(np.maximum(probabilities, 1e-12))
        times, heights, success, boundary = solutions[np.nanargmin(scores)]
        signal, jacobian = _forward(grid=grid, times=times, heights=heights, widths=widths)
        output, _ = _forward(grid=grid, times=times, heights=heights, widths=0.26 * widths)
        jacobian = (jacobian / noise[:, None, None]).reshape(measured.size, -1)
        information = jacobian.T @ jacobian
        covariance = np.full_like(information, np.nan)
        condition = np.inf
        if len(times):
            norm = np.linalg.norm(jacobian, axis=0)
            if np.all(norm > 0):
                _, singular, right = np.linalg.svd(jacobian / norm, full_matrices=False)
                if singular[-1] > singular[0] * max(jacobian.shape) * np.finfo(float).eps:
                    condition = singular[0] / singular[-1]
                    factor = right.T / singular / norm[:, None]
                    covariance = factor @ factor.T
        return JointResult(
            times=times,
            heights=heights,
            measured=measured,
            reconstructed=signal + baseline[:, None],
            output=output,
            widths=widths,
            baseline=baseline,
            scale=scale,
            noise=noise,
            units=units,
            seconds_per_sample=traces[0].dx if all(physical_time) else None,
            covariance=covariance,
            fisher_information=information,
            identifiability=condition,
            count_probabilities=probabilities,
            proposal=proposal,
            converged=success,
            boundary=boundary,
            criterion=criterion,
            fixed_count=fixed_count,
            check_count=getattr(self, "check_count", False),
        )


@dataclass(frozen=True, kw_only=True)
class Joint(Reference):
    """Neural count and location proposals with a shared-time Gaussian fit.

    Center an isolated cluster within 0.6 sigma of the window center.
    The pretrained Gaussian network sees the central 65 resampled points at sigma 5. The final fit uses original samples.
    Noise, baseline and amplitude use the same conventions as Reference.
    Set check_count=True to compare the proposal, runner-up and one lower
    count using BIC minus twice the network log probability. This heuristic
    can merge larger clusters. It is not a Bayesian posterior.
    """

    check_count: bool = False


@dataclass(frozen=True, kw_only=True)
class IntervalCalibration:
    """Split-conformal simultaneous radii for exchangeable correct-count clusters."""

    multiplier: float
    coverage: float
    size: int
    count: int
    channels: int

    @classmethod
    def fit(cls, *, records, coverage=0.95):
        """Calibrate on independent (result, times, heights) triples.

        Parameters
        ----------
        records : iterable
            Correct-count windows only. Supply sorted true times in samples and
            heights shaped (channels, count) in trace storage units.
        coverage : float
            Desired simultaneous coverage, conditional on correct count.

        Returns
        -------
        IntervalCalibration
            Order statistic of the maximum standardized absolute error.
        """
        scores = []
        shape = None
        for result, times, heights in records:
            if shape is None:
                shape = result.heights.shape
            if hasattr(times, "units"):
                if result.seconds_per_sample is None:
                    raise ValueError("Physical times require a sampling rate.")
                validate_quantity(times, unit="s", registry=ureg, name="times", shape=result.times.shape)
                times = times.m_as("s") / result.seconds_per_sample
            if len(heights) != len(result.units):
                raise ValueError("Supply truth for each detector.")
            converted = []
            for row, unit in zip(heights, result.units):
                if unit:
                    validate_quantity(row, unit=unit, registry=ureg, name="heights", shape=result.times.shape)
                    row = row.m_as(unit)
                elif hasattr(row, "units"):
                    raise ValueError("Physical heights require a physical signal.")
                converted.append(row)
            heights = np.asarray(converted)
            if result.heights.shape != shape or np.shape(heights) != shape or np.shape(times) != result.times.shape or not len(result.times) or np.any(np.diff(times) <= 0):
                raise ValueError("Use one correct nonzero event count, ordered times and channel layout.")
            error = np.r_[result.times - times, (result.heights - heights).ravel()]
            scores.append(np.max(abs(error) / result.cramer_rao))
        if not scores or not 0 < coverage < 1 or not np.isfinite(scores).all():
            raise ValueError("Use finite, identifiable calibration records and coverage between zero and one.")
        rank = int(np.ceil((len(scores) + 1) * coverage))
        if rank > len(scores):
            raise ValueError("Need more independent calibration windows for this coverage.")
        return cls(multiplier=float(np.sort(scores)[rank - 1]), size=len(scores), coverage=coverage, count=shape[1], channels=shape[0])

    def radii(self, *, result):
        """Return half widths for the same channel layout and event count."""
        if result.heights.shape != (self.channels, self.count):
            raise ValueError("Calibration requires the same count and channels.")
        return self.multiplier * result.cramer_rao

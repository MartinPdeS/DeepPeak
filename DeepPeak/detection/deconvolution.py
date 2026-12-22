"""Spectral and sparse Gaussian deconvolution."""

import numpy as np
from scipy.signal import find_peaks


def deconvolve_peaks(*, signal, sigma: float = 5.0, sparse: bool = True, regularization: float = 0.35):
    """Locate positive Gaussian pulses using a periodic inverse filter.

    Parameters
    ----------
    signal : array_like
        Baseline-subtracted real samples with typical isolated peak height one.
        Keep several pulse widths of background at both edges to avoid wraparound.
    sigma : float
        Known Gaussian standard deviation in samples.
    sparse : bool
        Use 80 accelerated nonnegative L1 iterations with the supplied penalty.
        False selects a linear Wiener filter with noise-to-signal ratio 0.15.

    regularization : float
        Nonnegative sparse penalty for normalized samples.

    Returns
    -------
    ndarray
        Integer sample indices at least four samples apart. Thresholds are
        fixed for normalized inputs and require validation under domain shift.
    """
    signal = np.asarray(signal)
    if signal.ndim != 1 or not signal.size or not np.isrealobj(signal) or not np.isfinite(signal).all() or not np.isfinite(sigma) or sigma <= 0 or regularization < 0 or not np.isfinite(regularization):
        raise ValueError("Expected finite real samples and positive sigma.")
    signal = signal.astype(float, copy=False)
    offsets = np.fft.fftfreq(len(signal)) * len(signal)
    response = np.fft.rfft(np.exp(-0.5 * (offsets / sigma) ** 2))
    data = np.fft.rfft(signal)
    power = abs(response) ** 2
    if not sparse:
        result = np.fft.irfft(response.conj() * data / (power + 0.15), n=len(signal))
        return find_peaks(result, prominence=0.08, distance=4)[0]
    estimate = np.zeros_like(signal)
    previous = estimate
    for step in range(80):
        gradient = np.fft.irfft(response.conj() * (response * np.fft.rfft(estimate) - data), n=len(signal))
        update = np.maximum(0, estimate - (gradient + regularization) / power.max())
        estimate = update + step / (step + 3) * (update - previous)
        previous = update
    return find_peaks(previous, height=0.08, distance=4)[0]

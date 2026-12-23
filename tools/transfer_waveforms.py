"""Descriptive transfer checks on unlabelled recordings from one run."""

from pathlib import Path
import numpy as np
import pandas as pd
from scipy.signal import find_peaks, resample_poly
import DeepPeak as dp


if __name__ == "__main__":
    for dilution in (1000, 300):
        path = Path("data/run_5_ref") / f"dilution_{dilution}x_1.csv"
        frame = pd.read_csv(path, skiprows=[1], nrows=500000)
        signal = frame["Channel A"].to_numpy()
        spacing = np.diff(frame["Time"].to_numpy()) * 1e-3
        np.testing.assert_allclose(spacing, np.median(spacing), rtol=1e-5, atol=1e-11)
        if dilution == 1000:
            _, peaks = find_peaks(signal, prominence=0.035, width=5)
            width = np.median(peaks["widths"]) / 2.355
            amplitude = max(np.percentile(peaks["prominences"], 90), 0.15)
            stride = max(1, round(width / 5))
            print("Approximate width, gain reference (V), decimation", width, amplitude, stride)
        data = resample_poly(signal - np.median(signal), 1, stride)
        trace = dp.Trace(signal=data, sampling_rate=1 / (stride * np.median(spacing)))
        for model in (dp.models.Waveform, dp.models.WaveformV2, dp.models.WaveformV3, dp.models.WaveformV4, dp.models.Scientific):
            result = model(sigma=width / stride, amplitude=amplitude).deconvolve(trace)
            print(path.name, result.diagnostics, "detected events", len(result.events))

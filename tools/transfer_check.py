"""Compare two distinct files using a fixed calibration threshold and block length."""

from pathlib import Path
import numpy as np
import pandas as pd
from scipy.signal import find_peaks
from DeepPeak import SignalCharacterizer

root = Path("data/run_5_ref")
for dilution in (1000, 300):
    path = root / f"dilution_{dilution}x_1.csv"
    trace = pd.read_csv(path, skiprows=[1], nrows=500000)
    signal = trace["Channel A"].to_numpy()
    seconds = trace["Time"].to_numpy() * 1e-3
    interval = np.median(np.diff(seconds))
    np.testing.assert_allclose(np.diff(seconds), interval, rtol=1e-5, atol=1e-11)
    if dilution == 1000:
        profile = SignalCharacterizer.from_trace(
            signal=signal, sampling_rate=1 / interval, half_window=180, prominence=0.035, acquisition=path.name
        )
        print("Training kernel FWHM in samples", np.sum(profile.kernel >= 0.5))
        synthetic = profile.generate(n_samples=10, sequence_length=50000, seed=18)
        print("Simulated arrivals", synthetic.labels.sum())
    peaks, props = find_peaks(signal, prominence=0.035, width=5)
    print(path.name, len(peaks), "events,", np.median(props["widths"]), "median width in samples")

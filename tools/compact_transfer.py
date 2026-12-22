"""Check frozen detector agreement on unlabelled 125 MHz dilution files."""

import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.signal import find_peaks, resample_poly
from DeepPeak.benchmarking import _match_peaks
from DeepPeak.detectors import Compact


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/run_5_ref"))
    args = parser.parse_args()
    detector = Compact()
    for dilution in (1000, 300):
        path = args.data / f"dilution_{dilution}x_1.csv"
        frame = pd.read_csv(path, skiprows=[1], nrows=500000)
        np.testing.assert_allclose(np.diff(frame["Time"].to_numpy() * 1e-3), 8e-9, rtol=0.002, atol=0)
        volts = frame["Channel A"].to_numpy()
        reference = find_peaks(volts, prominence=0.035, width=5)[0]
        signal = resample_poly((volts - np.median(volts)) / 0.15, 1, 6)
        positions = np.concatenate([events.positions for events in detector.stream(source=signal, chunk_size=8192)]) * 6
        left, right = _match_peaks(reference, positions, 12)
        print(path.name, dict(samples=len(volts), classical=len(reference), compact=len(positions), paired_within_96_ns=len(left)))

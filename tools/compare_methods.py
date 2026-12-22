"""Reproduce the doublet comparison with fixed detector settings and training budgets."""

import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks, find_peaks_cwt
from DeepPeak import deconvolve_peaks, Benchmark, DenseNet, Detector, UNet1D, WaveNet, Trainer
from DeepPeak.benchmarking import classical_detector, matched_filter


def derivative(signal):
    """Locate positive-to-negative crossings after smoothing."""
    smooth = gaussian_filter1d(signal, 2)
    return find_peaks(smooth, height=0.4, distance=4)[0]


def wavelet(signal):
    """Search for ridges spanning widths two to eight samples."""
    peaks = np.asarray(find_peaks_cwt(signal, np.arange(2, 9)), dtype=int)
    return peaks[signal[peaks] > 0.4]


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=Path("docs/source/benchmarks/methods.csv"))
    args = parser.parse_args()
    detectors = {
        "Height": lambda signal: find_peaks(signal, height=0.4, distance=7)[0],
        "Adaptive": classical_detector(),
        "Derivative": derivative,
        "Wavelet": wavelet,
        "Matched": matched_filter,
        "Wiener": lambda signal: deconvolve_peaks(signal=signal, sparse=False),
        "Sparse": lambda signal: deconvolve_peaks(signal=signal),
        "DeepPeakNet": Detector.from_pretrained(),
    }
    for architecture in [
        DenseNet(sequence_length=128, filters=(16, 24, 32)),
        WaveNet(sequence_length=128, num_filters=24),
        UNet1D(sequence_length=128, num_filters=8, num_levels=3),
    ]:
        trainer = Trainer(seed=73)
        signals, labels = trainer.simulate(count=2048)
        model = architecture.build()
        # A smooth location target trains the three linear output architectures.
        targets = gaussian_filter1d(labels[..., :1], 1.0, axis=1) * np.sqrt(2 * np.pi)
        for epoch in range(12):
            for batch in trainer.rng.permutation(len(signals)).reshape(-1, 32):
                model.train_on_batch(signals[batch], targets[batch])

        def locate(signal, network=model):
            """Threshold the trained location trace."""
            prediction = network(signal[None, :, None], training=False).numpy()[0, :, 0]
            return find_peaks(prediction, height=0.25, distance=4)[0]

        detectors[type(architecture).__name__] = locate
        print(type(architecture).__name__, flush=True)
    records = Benchmark.resolution(detectors=detectors).run()
    pd.DataFrame([row.to_dict() for row in records]).to_csv(args.output, index=False)

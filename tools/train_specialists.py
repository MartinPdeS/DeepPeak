"""Fit domain-specific synthetic pulse models and score independent simulations."""

from pathlib import Path
import numpy as np
import pandas as pd
from scipy.signal import resample_poly
from DeepPeak import Detector, SignalCharacterizer, Trainer
from DeepPeak.benchmarking import BenchmarkCase, classical_detector, evaluate_detector

root = Path("data/run_5_ref")
training = pd.read_csv(root / "dilution_1000x_1.csv", skiprows=[1], nrows=500000)["Channel A"].to_numpy()
profile = SignalCharacterizer.from_trace(
    signal=training, sampling_rate=125e6, half_window=180, prominence=0.035, acquisition="1000x"
)
# In normalized units, 0.15 V corresponds to one and six ADC samples to one model sample.
support = np.arange(-180, 181) / 6
for domain in ("flow", "photon"):
    for seed, count in [(95, 2048), (845, 128)]:
        trainer = Trainer(seed=seed)
        signals, labels = trainer.simulate(count=count, spacing=6, noise=0.04)
        if domain == "flow":
            labels[..., 5] = labels[..., 4]
            for row, index in np.argwhere(labels[..., 0]):
                center = index + labels[row, index, 1]
                width = labels[row, index, 3]
                distance = (np.arange(128) - center) * (74 / 6 / 2.355) / width
                labels[row, :, 5] += labels[row, index, 2] * np.interp(
                    distance, support, profile.kernel, left=0, right=0
                )
            signals[..., 0] = labels[..., 5] + trainer.rng.normal(0, 0.015, labels.shape[:2])
        else:
            # 25 detected counts per unit peak height, two background counts per bin.
            expected = 25 * (labels[..., 5] - labels[..., 4]) + 2
            signals[..., 0] = (trainer.rng.poisson(expected) - 2) / 25 + labels[..., 4]
        if seed == 95:
            model = trainer.fit(signals=signals, labels=labels, epochs=12)
            model.save(f"DeepPeak/weights/deeppeak-{domain}.keras")
        else:
            cases = []
            for signal, label in zip(signals, labels):
                indices = np.flatnonzero(label[:, 0])
                cases.append(BenchmarkCase(domain, 0, signal[:, 0], indices, label[indices, 2]))
            for name, detector in [
                ("Classical", classical_detector()),
                (domain, Detector(model=model, threshold=0.4)),
            ]:
                print(evaluate_detector(name, detector, cases, tolerance=2)[0], flush=True)
    if domain == "flow":
        heldout = pd.read_csv(root / "dilution_300x_1.csv", skiprows=[1], nrows=500000)["Channel A"].to_numpy()
        normalized = resample_poly((heldout - profile.baseline) / 0.15, 1, 6)
        print(
            "300x detections", len(Detector(model=model, threshold=0.4).detect(normalized).positions), flush=True
        )

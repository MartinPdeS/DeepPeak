"""Measure off-design recovery with a frozen nominal V2 and Standard calibration."""

import numpy as np
import pandas as pd
from evaluate_v2 import score
from DeepPeak.fpga import Pipeline
from DeepPeak.waveforms import _read_peaks


if __name__ == "__main__":
    rng = np.random.default_rng(411630)
    samples = np.arange(128)
    trials = 256
    rows = []
    for case in (
        "nominal",
        "width4",
        "width6",
        "weak",
        "low_noise",
        "high_noise",
        "broad_single",
        "triplet",
        "ringing",
        "clipped",
        "drift",
    ):
        width = {"width4": 4, "width6": 6, "broad_single": 6.25}.get(case, 5)
        noise = {"low_noise": 0.005, "high_noise": 0.07}.get(case, 0.035)
        offsets = {"broad_single": [0], "triplet": [-8, 0, 8]}.get(case, [-4, 4])
        centers = rng.uniform(53, 75, (trials, 1)) + offsets
        heights = rng.uniform(0.45, 1.3, centers.shape)
        if case == "weak":
            heights[:, 0] = 1.25
            heights[:, 1] = 0.25
        signal = (
            np.exp(-0.5 * ((samples[None, :, None] - centers[:, None, :]) / width) ** 2) * heights[:, None, :]
        ).sum(2)
        if case == "ringing":
            signal[:, 6:] -= 0.09 * signal[:, :-6]
        if case == "drift":
            signal += np.linspace(-0.08, 0.08, len(samples))
        signal += rng.normal(0, noise, signal.shape)
        if case == "clipped":
            signal = np.minimum(signal, 1.1)
        for name, setting in [
            (model, sigma)
            for model in ("standard", "v2")
            for sigma in ((5, width) if case in ("width4", "width6") else (5,))
        ]:
            core = Pipeline(model=name, sigma=setting)
            adc = np.rint(np.pad(signal, ((0, 0), (24, 24))).ravel() * 4096).astype(int)
            output = core.run(adc=adc)["waveform"][core.latency :].reshape(trials, -1)[:, 24:-24] / 4096
            totals = np.zeros(4)
            for record, c, h in zip(output, centers, heights):
                _, positions, amplitudes = _read_peaks(values=record, height=0.2, prominence=0.2, interpolate=True)
                totals += score(positions=positions, amplitudes=amplitudes, centers=c, heights=h)
            rows.append([case if setting == 5 else case + "_calibrated", name, trials, *totals.astype(int)])
    table = pd.DataFrame(rows, columns=["case", "model", "trials", "timing", "joint", "extra", "missed"])
    table.to_csv("docs/source/benchmarks/v2-robustness.csv", index=False)
    print(table.pivot(index="case", columns="model", values="joint"))

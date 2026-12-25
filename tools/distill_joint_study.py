"""Compare quantized students with and without Scientific waveform distillation."""

import argparse
from pathlib import Path
import DeepPeak as dp
import numpy as np

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--output", type=Path, required=True)
args = parser.parse_args()
x = np.arange(80)
controls = 3 + 100 * np.exp(-0.5 * ((x - 40) / 5) ** 2) + np.random.default_rng(16).normal(0, 2, (16, 80))
instrument = dp.Instrument.calibrate(signals=controls, sampling_rate=2e6)
train, _, test = instrument.simulate(n_signals=160, seed=188, shape="gaussian", noise_model="white").split()
for enabled in (False, True):
    model = dp.models.WaveformV4.train(dataset=train, profile="nano", steps=120, scientific_teacher=enabled)
    core = model.to_fpga()
    output = np.stack([model.deconvolve(test[i]).output for i in range(len(test))])
    target = np.stack([np.exp(-0.5 * ((np.arange(output.shape[1])[:, None] - e.positions) / (0.26 * e.widths)) ** 2) @ e.heights for e in test.events])
    print(enabled, core.latency, core.resources, np.sqrt(np.mean((target - output) ** 2)), flush=True)
    if enabled:
        core.export(directory=args.output)

"""Reproduce the nine compact waveform banks from bundled V3 weights."""

import argparse
from pathlib import Path
from DeepPeak.training_v4 import fit

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--profile", choices=["nano", "standard", "precision"], required=True)
args = parser.parse_args()
for sigma, suffix, steps in [(5, "", 6500), (3.5, "-narrow", 3500), (9, "-wide", 3500)]:
    weights = fit(profile=args.profile, steps=steps, seed=483971, sigma=sigma)
    (Path(__file__).resolve().parents[1] / "DeepPeak/weights" / f"v4-{args.profile}{suffix}.npz").write_bytes(weights)
    print(args.profile, sigma, len(weights), flush=True)

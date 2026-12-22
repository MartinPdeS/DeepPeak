"""Reproduce the compact local synthetic model library."""

import argparse
from pathlib import Path
from DeepPeak.multitask import Trainer

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--output", type=Path, default=Path("DeepPeak/weights"))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    for name, filters, spacing, noise in [
        ("general", 24, 9, 0.16),
        ("overlap", 24, 4, 0.10),
        ("low-snr", 24, 9, 0.32),
        ("lite", 8, 9, 0.16),
    ]:
        trainer = Trainer(filters=filters)
        signals, labels = trainer.simulate(count=2048, spacing=spacing, noise=noise)
        model = trainer.fit(signals=signals, labels=labels, epochs=args.epochs)
        model.save(args.output / f"deeppeak-{name}.keras")
        print(name, flush=True)

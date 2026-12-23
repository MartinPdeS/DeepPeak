"""Regenerate the calibrated, paired resolution sweep for all four CNNs and Sparse."""

import DeepPeak as dp


if __name__ == "__main__":
    models = [dp.models.WaveformTiny(), dp.models.Waveform(), dp.models.WaveformXL(), dp.models.WaveformV2(), dp.models.Sparse()]
    report = dp.Benchmark(models=models).run()
    report.table.to_csv("docs/source/benchmarks/conditioned.csv", index=False, float_format="%.6g")
    print(report.table.pivot(index=["sigma_samples", "gap_samples"], columns="model", values="joint"))

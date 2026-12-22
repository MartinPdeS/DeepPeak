"""Measure throughput, traced allocations and event parity on a reproducible long trace."""

from time import perf_counter
import tracemalloc
import numpy as np
from DeepPeak import Detector

samples = np.arange(262144)
signal = np.random.default_rng(501).normal(0, 0.03, len(samples))
for center in range(128, len(samples) - 30, 117):
    signal[center - 25 : center + 26] += np.exp(-0.5 * (np.arange(-25, 26) / 5) ** 2)
for name, detector in [("Classical", Detector()), ("Lite", Detector.from_pretrained("deeppeak-lite"))]:
    detector.detect(signal[:1024])
    reference = detector.detect(signal)
    tracemalloc.start()
    start = perf_counter()
    events = np.concatenate([batch.positions for batch in detector.stream(source=signal, chunk_size=8192)])
    elapsed = perf_counter() - start
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    np.testing.assert_allclose(events, reference.positions, atol=0.001, rtol=0)
    print(name, len(events), round(len(signal) / elapsed), "samples/s", peak, "peak Python-traced bytes")

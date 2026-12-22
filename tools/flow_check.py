"""Measure event recovery on a seeded FlowCyPy bead acquisition."""

import numpy as np
from FlowCyPy.units import ureg
from FlowCyPy.systems.bd import facs_canto
from FlowCyPy.samples.beads import microbeads
from DeepPeak import Detector
from DeepPeak.benchmarking import _match_peaks

instrument = facs_canto(
    optical_power=200 * ureg.mW, threshold=0.4 * ureg.nV, background_power=0.1 * ureg.nW, include_rin_noise=False
)
sample = microbeads(
    name="Reference", diameter=100 * ureg.nm, refractive_index=1.39, concentration=2e7 * ureg.particle / ureg.mL
)
instrument.fluidics.scatterer_collection.add_population(sample)
record = instrument.run(run_time=10 * ureg.ms, random_state=42)
analog = record.signal.analog
time = analog["Time"].m_as("us")
forward = analog["forward"].m_as("nV")
truth = record.match_ground_truth(detector="forward", tolerance=0.5 * ureg.us).events
arrival = truth.Time.m_as("us")
interval = np.median(np.diff(time))
events = Detector(threshold=0.4, sigma=0.25 / interval).detect(forward)
rows, _ = _match_peaks(arrival, np.interp(events.positions, np.arange(len(time)), time), 0.5)
print("Arrivals, detections and matches within 0.5 us", len(arrival), len(events.positions), len(rows))

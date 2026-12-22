"""Locate two pulses by prominence and read their arrival times in microseconds."""

import numpy as np
import DeepPeak as dp
from TypedUnit import ureg

samples = np.array([0, 20, 140, 10, 0, 80, 0]) * ureg.mV
trace = dp.Trace(signal=samples, sampling_rate=2 * ureg.MHz)
detector = dp.detectors.Prominence(prominence=50 * ureg.mV)
events = trace.detect(detector)

print(events.times.m_as("us"))             # [1.  2.5]
print(events.observed_values.m_as("mV"))  # [140.  80.]

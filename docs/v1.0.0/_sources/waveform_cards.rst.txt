Waveform model cards
====================

Each entry summarizes 512 trials per condition at five samples per input σ.
The nominal separation is eight samples with 0.035 RMS white noise.
Joint success requires no missing or extra events, timing within two
samples and both heights within 10%. Intervals are 95% Wilson intervals.
Timing RMSE and relative height bias use matched detections only.
The weak condition sets the second height to one quarter of the first.
Each model uses its own target width. V3 and V4 use a learned height head.
Raw counts of extra detections on singles measure false splits.
The resolution column uses the smallest tested separation reaching 80% joint
success. All scores are synthetic. Products count nonzero coefficients,
and latency covers the waveform alone. See :doc:`waveform_v4` for training restrictions.

standard
--------

* **Joint recovery** 78.3% (74.5% to 81.7%).
* **Weak neighbour** 10.9%. **Resolution** 10 samples.
* **Waveform RMSE** 0.0242 reference heights. **Timing RMSE** 0.285 samples.
* **Height bias** -2.0%. **Active sample coverage** unavailable.
* **False splits** 0 extra events.
* **FPGA** 1530 products, 66 clocks and 78.3% joint recovery.

tiny
----

* **Joint recovery** 54.9% (50.6% to 59.1%).
* **Weak neighbour** 6.1%. **Resolution** unreached.
* **Waveform RMSE** 0.0301 reference heights. **Timing RMSE** 0.346 samples.
* **Height bias** -3.7%. **Active sample coverage** unavailable.
* **False splits** 0 extra events.
* **FPGA** 432 products, 61 clocks and 54.9% joint recovery.

v2
--

* **Joint recovery** 82.0% (78.5% to 85.1%).
* **Weak neighbour** 3.1%. **Resolution** 8 samples.
* **Waveform RMSE** 0.0250 reference heights. **Timing RMSE** 0.286 samples.
* **Height bias** -1.5%. **Active sample coverage** unavailable.
* **False splits** 0 extra events.
* **FPGA** 1535 products, 66 clocks and 82.0% joint recovery.

v3-nano
-------

* **Joint recovery** 30.7% (26.8% to 34.8%).
* **Weak neighbour** 0.0%. **Resolution** unreached.
* **Waveform RMSE** 0.0617 reference heights. **Timing RMSE** 0.714 samples.
* **Height bias** +4.5%. **Active sample coverage** 94.3%.
* **False splits** 0 extra events.
* **FPGA** 99 products, 33 clocks and 27.7% joint recovery.

v3-precision
------------

* **Joint recovery** 87.5% (84.4% to 90.1%).
* **Weak neighbour** 4.1%. **Resolution** 8 samples.
* **Waveform RMSE** 0.0275 reference heights. **Timing RMSE** 0.300 samples.
* **Height bias** -0.3%. **Active sample coverage** 96.1%.
* **False splits** 0 extra events.
* **FPGA** 1199 products, 66 clocks and 87.5% joint recovery.

v3-standard
-----------

* **Joint recovery** 71.1% (67.0% to 74.9%).
* **Weak neighbour** 0.2%. **Resolution** 10 samples.
* **Waveform RMSE** 0.0340 reference heights. **Timing RMSE** 0.403 samples.
* **Height bias** +1.6%. **Active sample coverage** 97.6%.
* **False splits** 0 extra events.
* **FPGA** 399 products, 61 clocks and 70.9% joint recovery.

v4-nano
-------

* **Joint recovery** 29.7% (25.9% to 33.8%).
* **Weak neighbour** 0.0%. **Resolution** unreached.
* **Waveform RMSE** 0.0713 reference heights. **Timing RMSE** 0.682 samples.
* **Height bias** -0.7%. **Active sample coverage** 87.9%.
* **False splits** 0 extra events.
* **FPGA** 64 products, 30 clocks and 25.4% joint recovery.

v4-precision
------------

* **Joint recovery** 75.0% (71.1% to 78.6%).
* **Weak neighbour** 12.3%. **Resolution** 10 samples.
* **Waveform RMSE** 0.0283 reference heights. **Timing RMSE** 0.319 samples.
* **Height bias** +1.4%. **Active sample coverage** 96.6%.
* **False splits** 0 extra events.
* **FPGA** 768 products, 65 clocks and 74.8% joint recovery.

v4-standard
-----------

* **Joint recovery** 66.2% (62.0% to 70.2%).
* **Weak neighbour** 0.2%. **Resolution** 10 samples.
* **Waveform RMSE** 0.0368 reference heights. **Timing RMSE** 0.451 samples.
* **Height bias** +1.9%. **Active sample coverage** 96.3%.
* **False splits** 0 extra events.
* **FPGA** 256 products, 59 clocks and 65.8% joint recovery.

waveform
--------

* **Joint recovery** 80.9% (77.2% to 84.0%).
* **Weak neighbour** 13.5%. **Resolution** 8 samples.
* **Waveform RMSE** 0.0242 reference heights. **Timing RMSE** 0.294 samples.
* **Height bias** -1.4%. **Active sample coverage** unavailable.
* **False splits** 0 extra events.
* **FPGA** 1546 products, 66 clocks and 80.7% joint recovery.

xl
--

* **Joint recovery** 73.0% (69.0% to 76.7%).
* **Weak neighbour** 17.6%. **Resolution** 10 samples.
* **Waveform RMSE** 0.0256 reference heights. **Timing RMSE** 0.303 samples.
* **Height bias** -2.9%. **Active sample coverage** unavailable.
* **False splits** 0 extra events.
* **FPGA** 3743 products, 71 clocks and 72.9% joint recovery.

Why two pulses can look like one
================================

Suppose a detector records voltages at uniformly spaced samples. For
Gaussian pulses of common width, a simple signal model is

.. math::

   y_i = b_i + \sum_j A_j \exp\left[-\frac{(i-c_j)^2}{2\sigma^2}\right]
         + \epsilon_i .

Here the center :math:`c_j` and standard deviation :math:`\sigma` are in
samples. The baseline, pulse amplitudes and noise have the same voltage
unit. Divide sample offsets by the sampling rate to convert them to seconds.

.. image:: _static/hero.svg
   :alt: Two Gaussian pulses with heights of 1 V and 0.6 V produce a single maximum.
   :width: 520px
   :align: center

Reading the peak height
-----------------------

The two centers in the illustration are eight samples apart. Each pulse
has a standard deviation of six samples. At the second center, the first
pulse contributes :math:`1.0\,\exp(-8^2/(2\cdot6^2)) \approx 0.411` V.
With no baseline or noise the observed voltage is about 1.011 V, even
though the second pulse alone contributes only 0.6 V.

Prominence measures a maximum's rise above its local contour. It helps
when the baseline drifts. A component that produces no separate local
maximum has no prominence of its own.

Estimating two amplitudes
-------------------------

With prescribed centers, a shared width and a known baseline, the two
baseline-corrected center measurements satisfy

.. math::

   \begin{bmatrix} y_1 \\ y_2 \end{bmatrix}
   =
   \begin{bmatrix}1 & r \\ r & 1\end{bmatrix}
   \begin{bmatrix} A_1 \\ A_2 \end{bmatrix},
   \qquad r = \exp\left[-\frac{(c_1-c_2)^2}{2\sigma^2}\right].

As the centers approach each other, :math:`r` approaches one. Small
measurement errors then cause large changes in the individual amplitudes.
At identical centers only the sum is identifiable.

Run :doc:`the two-pulse example <gallery/analysis/overlapping_pulses>` to
check the values. When the centers are unknown, :doc:`refine candidates
<workflows>` and inspect the residuals. Several different pulse sequences
can produce similar residuals. Use :doc:`labelled tests <benchmarks>` to
assess count and location accuracy separately.

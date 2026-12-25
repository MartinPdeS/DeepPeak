DeepPeak
========

.. image:: https://raw.githubusercontent.com/MartinPdeS/DeepPeak/HEAD/docs/images/logo-light.svg#gh-light-mode-only
   :alt: DeepPeak logo
   :width: 540px

.. image:: https://raw.githubusercontent.com/MartinPdeS/DeepPeak/HEAD/docs/images/logo-dark.svg#gh-dark-mode-only
   :alt: DeepPeak logo
   :width: 540px

|mps-pypi| |mps-downloads| |mps-pypi-release|

|mps-conda| |mps-conda-downloads| |mps-conda-release|

DeepPeak sharpens overlapping pulses in one-dimensional signals. Its
pretrained neural networks return one amplitude per sample. Inspect their
output and measure individual events. The Streaming models also export
fixed-latency SystemVerilog. The base install works without TensorFlow.

`Documentation <https://martinpdes.github.io/DeepPeak/>`__ · `Synchronized detectors <https://martinpdes.github.io/DeepPeak/docs/latest/joint.html>`__ · `Examples <https://martinpdes.github.io/DeepPeak/docs/latest/examples.html>`__ · `Benchmarks <https://martinpdes.github.io/DeepPeak/docs/latest/benchmarks.html>`__

|mps-docs| |mps-python|

.. figure:: https://raw.githubusercontent.com/MartinPdeS/DeepPeak/HEAD/docs/images/conditioned.svg

   Fifteen simulated pulses in 200 µs. Purple shows the direct CNN output
   and dashed orange the desired waveform. The highlighted pair merges in
   all three networks despite a small reconvolution residual.


Sharpen a noisy doublet
-----------------------

For physical signals, supply a frequency quantity and compatible signal units.
At 2 MHz, a 2.5 µs Gaussian standard deviation spans five samples.
The target preserves isolated pulse heights and reduces width to 30%.

.. code-block:: python

   import matplotlib.pyplot as plt
   import numpy as np
   import DeepPeak as dp
   from TypedUnit import ureg

   samples = np.arange(128)
   pulses = np.exp(-0.5 * ((samples[:, None] - [54, 62]) / 5)**2)
   signal = pulses @ [150, 100] + np.random.default_rng(42).normal(0, 3, 128)
   trace = dp.Trace(signal=signal * ureg.mV, sampling_rate=2 * ureg.MHz)

   model = dp.models.Waveform(sigma=2.5 * ureg.us, amplitude=150 * ureg.mV)
   result = model.deconvolve(trace)
   print(result.deconvolved.m_as("mV"))
   result.plot(show_uncertainty=True)
   plt.show()

`View the example source <https://github.com/MartinPdeS/DeepPeak/blob/HEAD/docs/snippets/waveform.py>`__.

Installation
------------

Use Python 3.10 or later.

.. code-block:: bash

   python -m pip install "DeepPeak>=1.0.0"

Instrument-specific training runs on NumPy with the base dependencies.
For TensorFlow training, use ``python -m pip install "DeepPeak[ml]>=1.0.0"``.

Choose a waveform model
-----------------------

* **Instrument** — For a repeatable pulse shape, run ``dp.Instrument.from_trace(trace=controls).train(n_signals=1_000_000)`` on a separate acquisition of isolated pulses. The resulting network uses the measured response. See the `asymmetric pulse example <https://martinpdes.github.io/DeepPeak/docs/latest/gallery/inverse/instrument_training.html>`_.
* **Scientific** — Inspect the offline neural waveform and its estimated error. Use ``response="gaussian"`` for a known Gaussian width or the default adaptive model for variable pulse shapes. See the `200 µs comparison <https://martinpdes.github.io/DeepPeak/docs/latest/gallery/inverse/scientific.html>`_. Both checkpoints ship in this checkout.
* **Streaming** — Choose ``profile="precision"`` for V3 Precision or ``"standard"`` and ``"nano"`` for smaller V4 FPGA designs.
* **Waveform** — Start here for a calibrated Gaussian width of four to six samples.
* **WaveformV4** — Use six parallel outputs, including local width. Compare the smaller FPGA cores with V3 on held-out doublets using ``dp.models.leaderboard()``.
* **WaveformV3** — Get three direct waveform resolutions, local height and estimated error in parallel. See the `five outputs on overlapping signals <https://martinpdes.github.io/DeepPeak/docs/latest/gallery/inverse/waveform_v3.html>`_.
* **WaveformV2** — Try a narrower target and interpolated peaks. Calibrate the width on isolated references first.
* **WaveformTiny** — Use fewer products and a 61-clock streaming delay.
* **WaveformXL** — Compare a larger network on the same measurement.
* **Sparse** — Compare against an offline sparse locator with local fitting.

``result.deconvolved`` gives the waveform. Use ``result.events`` to extract
event estimates, or ``result.residual`` to check the forward model.
See the `resolution study <https://martinpdes.github.io/DeepPeak/docs/latest/conditioned.html>`__
before interpreting close pairs. Accuracy figures come from simulation.

Choose a workflow
-----------------

* **Measured data** — `Load a CSV and check its units <https://martinpdes.github.io/DeepPeak/docs/latest/guides/experimental_traces.html>`__.
* **Overlapping pulses** — `Fit individual amplitudes and inspect residuals <https://martinpdes.github.io/DeepPeak/docs/latest/workflows.html>`__.
* **CPU inference** — Try the experimental ``dp.detectors.Compact()`` in DeepPeak 0.8.0 or later without TensorFlow. See the `model card <https://martinpdes.github.io/DeepPeak/docs/latest/compact.html>`__.
* **Neural detection** — `Check the six model cards <https://martinpdes.github.io/DeepPeak/docs/latest/model_cards.html>`__ or `train WaveNet in Colab <https://colab.research.google.com/github/MartinPdeS/DeepPeak/blob/master/notebooks/wavenet_training.ipynb>`__.
* **Validation** — `Compare detection limits <https://martinpdes.github.io/DeepPeak/docs/latest/benchmarks.html>`__ across noise levels, pulse spacings and shapes.

On 24 synthetic traces with the spacing shown above, the general neural
model recovered 96 of 102 events. The classical baseline recovered 27.
Sparse deconvolution had the highest mean F1 in a separate sweep of
25 noise and spacing conditions with the true Gaussian width supplied.

Contributing
------------

|mps-ci| |mps-coverage|

For development setup, tests, and pull requests, see the `contributing guide <https://github.com/MartinPdeS/DeepPeak/blob/HEAD/CONTRIBUTING.md>`__.

Contact
-------

For questions, contact `Martin Poinsinet de Sivry-Houle <mailto:martin.poinsinet.de.sivry@gmail.com?subject=DeepPeak>`__.

License
-------

Read the `DeepPeak license <https://github.com/MartinPdeS/DeepPeak/blob/HEAD/LICENSE>`__.

.. |mps-python| image:: https://img.shields.io/pypi/pyversions/deeppeak.svg?style=flat&labelColor=282D35&logoColor=white&label=Python&logo=python&color=505E70
   :height: 22px
   :alt: Supported Python versions
   :target: https://pypi.org/project/deeppeak/

.. |mps-pypi| image:: https://img.shields.io/pypi/v/deeppeak.svg?style=flat&labelColor=282D35&logoColor=white&label=PyPI&logo=pypi&color=23679C
   :width: 110px
   :height: 22px
   :alt: PyPI version
   :target: https://pypi.org/project/deeppeak/

.. |mps-downloads| image:: https://img.shields.io/badge/dynamic/xml?url=https%3A%2F%2Fpepy.tech%2Fbadge%2Fdeeppeak&query=%28%2F%2F%2A%5Blocal-name%28%29%3D%27text%27%5D%29%5Blast%28%29%5D%2Ftext%28%29&style=flat&labelColor=282D35&logoColor=white&label=Total+downloads&logo=simpleanalytics&color=23679C
   :width: 165px
   :height: 22px
   :alt: Total PyPI downloads
   :target: https://pepy.tech/projects/deeppeak

.. |mps-pypi-release| image:: https://img.shields.io/badge/dynamic/xml?url=https%3A%2F%2Fpypi.org%2Frss%2Fproject%2Fdeeppeak%2Freleases.xml&query=substring%28%2Frss%2Fchannel%2Fitem%5B1%5D%2FpubDate%2C+6%2C+11%29&style=flat&labelColor=282D35&logoColor=white&label=Released&logo=pypi&color=23679C
   :width: 167px
   :height: 22px
   :alt: Latest PyPI release date
   :target: https://pypi.org/project/deeppeak/#history

.. |mps-docs| image:: https://img.shields.io/github/actions/workflow/status/MartinPdeS/DeepPeak/deploy_documentation.yml?style=flat&labelColor=282D35&logoColor=white&label=Docs&logo=readthedocs
   :height: 22px
   :alt: Documentation
   :target: https://martinpdes.github.io/DeepPeak/

.. |mps-ci| image:: https://img.shields.io/github/actions/workflow/status/MartinPdeS/DeepPeak/tests.yml?style=flat&labelColor=282D35&logoColor=white&label=Tests&logo=githubactions
   :height: 22px
   :alt: Tests
   :target: https://github.com/MartinPdeS/DeepPeak/actions/workflows/tests.yml

.. |mps-coverage| image:: https://img.shields.io/badge/dynamic/xml?url=https%3A%2F%2Fraw.githubusercontent.com%2FMartinPdeS%2FDeepPeak%2Fpython-coverage-comment-action-data%2Fbadge.svg&query=%28%2F%2F%2A%5Blocal-name%28%29%3D%27text%27%5D%29%5Blast%28%29%5D%2Ftext%28%29&style=flat&labelColor=282D35&logoColor=white&label=Coverage&logo=codecov&color=505E70
   :height: 22px
   :alt: Test coverage
   :target: https://htmlpreview.github.io/?https://github.com/MartinPdeS/DeepPeak/blob/python-coverage-comment-action-data/htmlcov/index.html

.. |mps-conda| image:: https://img.shields.io/conda/vn/martinpdes/deeppeak?style=flat&labelColor=282D35&logoColor=white&label=Conda&logo=anaconda&color=286A50
   :width: 110px
   :height: 22px
   :alt: Conda version
   :target: https://anaconda.org/martinpdes/deeppeak

.. |mps-conda-downloads| image:: https://img.shields.io/conda/dn/martinpdes/deeppeak?style=flat&labelColor=282D35&logoColor=white&label=Total+downloads&logo=simpleanalytics&color=286A50
   :width: 165px
   :height: 22px
   :alt: Total Conda downloads
   :target: https://anaconda.org/martinpdes/deeppeak

.. |mps-conda-release| image:: https://img.shields.io/badge/dynamic/xml?url=https%3A%2F%2Fanaconda.org%2Fmartinpdes%2Fdeeppeak%2Fbadges%2Flatest_release_date.svg&query=%28%2F%2F%2A%5Blocal-name%28%29%3D%27text%27%5D%29%5Blast%28%29%5D%2Ftext%28%29&style=flat&labelColor=282D35&logoColor=white&label=Released&logo=anaconda&color=286A50
   :width: 167px
   :height: 22px
   :alt: Latest Conda release date
   :target: https://anaconda.org/martinpdes/deeppeak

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

DeepPeak finds pulses in noisy one-dimensional signals and estimates when
they arrived and how large they were. Start with a prominence threshold,
fit overlapping pulses, or compare detectors on simulated traces with
known event times and amplitudes.

`Documentation <https://martinpdes.github.io/DeepPeak/>`__ · `Examples <https://martinpdes.github.io/DeepPeak/docs/latest/examples.html>`__ · `Benchmarks <https://martinpdes.github.io/DeepPeak/docs/latest/benchmarks.html>`__

|mps-docs| |mps-python|

.. figure:: https://raw.githubusercontent.com/MartinPdeS/DeepPeak/HEAD/docs/images/overlap-comparison.svg

   Six Gaussian pulses are 11 samples apart. On this simulated trace the
   classical detector finds one peak. The neural locator proposes six centers,
   and a joint fit uses the known width to estimate their heights.


Measure arrival times in microseconds
-------------------------------------

The example uses the experimental API introduced in 0.7.0. At 2 MHz, each
sample spans 0.5 µs. Both peaks exceed 50 mV of local prominence.

.. code-block:: python

   import numpy as np
   import DeepPeak as dp
   from TypedUnit import ureg

   samples = np.array([0, 20, 140, 10, 0, 80, 0]) * ureg.mV
   trace = dp.Trace(signal=samples, sampling_rate=2 * ureg.MHz)
   detector = dp.detectors.Prominence(prominence=50 * ureg.mV)
   events = trace.detect(detector)

   print(events.times.m_as("us"))             # [1.  2.5]
   print(events.observed_values.m_as("mV"))  # [140.  80.]

`View the example source <https://github.com/MartinPdeS/DeepPeak/blob/HEAD/docs/snippets/detect.py>`__.

Installation
------------

Use Python 3.10 or later. The example above requires DeepPeak 0.7.0 or later.

.. code-block:: bash

   python -m pip install "DeepPeak>=0.8.0"

For Keras detectors and training, use ``python -m pip install "DeepPeak[ml]>=0.8.0"``.
Classical detection and fitting work without TensorFlow.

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

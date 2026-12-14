DeepPeak
========

.. image:: https://raw.githubusercontent.com/MartinPdeS/DeepPeak/HEAD/docs/images/logo-light.svg#gh-light-mode-only
   :alt: DeepPeak logo
   :width: 100%

.. image:: https://raw.githubusercontent.com/MartinPdeS/DeepPeak/HEAD/docs/images/logo-dark.svg#gh-dark-mode-only
   :alt: DeepPeak logo
   :width: 100%

|mps-pypi| |mps-downloads| |mps-pypi-release|

|mps-conda| |mps-conda-downloads| |mps-conda-release|

Detect peaks in noisy traces, validate their positions against synthetic ground truth,
and compare classical and neural detectors.

`Usage guide <https://github.com/MartinPdeS/DeepPeak/blob/HEAD/USAGE.rst>`__ · `Documentation <https://martinpdes.github.io/DeepPeak/>`__ · `Training notebook ↗ <https://colab.research.google.com/github/MartinPdeS/DeepPeak/blob/master/notebooks/wavenet_training.ipynb>`__

|mps-docs| |mps-python|

Installation
------------

Requires Python ``>=3.10``.

**PyPI**

.. code-block:: bash

   python -m pip install DeepPeak

**Conda · martinpdes channel**

.. code-block:: bash

   conda install -c martinpdes deeppeak

Detect peaks in one trace
-------------------------

Locate peaks that cross an absolute signal threshold.

.. code-block:: python

   from DeepPeak import HeightPeakTrigger, detect_peaks

   samples = [0.0, 0.2, 1.4, 0.1, 0.0]
   result = detect_peaks(samples, trigger=HeightPeakTrigger(height=1.0))
   print(result.peak_indices)  # [2]
   print(result.peak_values)   # [1.4]

.. figure:: https://raw.githubusercontent.com/MartinPdeS/DeepPeak/HEAD/docs/images/quickstart-peak.svg

   With a threshold of 1.0, DeepPeak finds one peak at sample 2 with amplitude 1.4.

`View the example source <https://github.com/MartinPdeS/DeepPeak/blob/HEAD/docs/examples/detection/detect_peaks.py>`__.

Contributing
------------

|mps-ci| |mps-coverage|

For an editable source installation:

.. code-block:: bash

   git clone https://github.com/MartinPdeS/DeepPeak.git
   cd DeepPeak
   python -m pip install -e .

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

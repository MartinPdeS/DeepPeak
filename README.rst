DeepPeak
========

.. image:: https://raw.githubusercontent.com/MartinPdeS/DeepPeak/HEAD/docs/images/logo.png
   :alt: DeepPeak logo
   :width: 100%

Peak detection, trace analysis, and dilution-series tooling for 1D signals.

|mps-docs| |mps-python|

Locate peaks in noisy one-dimensional traces and compare detections with known
positions in synthetic data. Use classical detection on a single trace, then compare
its results with a trained deconvolution model.

See the `usage guide <https://github.com/MartinPdeS/DeepPeak/blob/HEAD/USAGE.rst>`__ for further examples and implementation details.
Open the `project notebook in Colab <https://colab.research.google.com/github/MartinPdeS/DeepPeak/blob/master/notebooks/wavenet_training.ipynb>`__.

Installation
------------

|mps-pypi| |mps-downloads| |mps-pypi-release|

|mps-conda| |mps-conda-downloads| |mps-conda-release|

Requires Python ``>=3.10``.

.. code-block:: console

   $ python -m pip install DeepPeak

Install from the ``martinpdes`` Conda channel:

.. code-block:: console

   $ conda install -c martinpdes deeppeak

For an editable source installation:

.. code-block:: console

   $ git clone https://github.com/MartinPdeS/DeepPeak.git
   $ cd DeepPeak
   $ python -m pip install -e .

Detect peaks in one trace
-------------------------

.. code-block:: python

   """
   Detect events in one measured trace
   ===================================

   Locate peaks that cross an absolute signal threshold.
   """

   from DeepPeak import HeightPeakTrigger, detect_peaks

   samples = [0.0, 0.2, 1.4, 0.1, 0.0]
   result = detect_peaks(samples, trigger=HeightPeakTrigger(height=1.0))
   print(result.peak_indices)  # [2]
   print(result.peak_values)   # [1.4]

Documentation
-------------

Use the `DeepPeak documentation <https://martinpdes.github.io/DeepPeak/>`__ to work through
examples and look up the inputs and return values of individual functions.

Contributing
------------

|mps-ci| |mps-coverage|

Bug reports, worked examples, and documentation corrections are welcome.
To set up a development checkout and run the tests, follow the `contributing guide <https://github.com/MartinPdeS/DeepPeak/blob/HEAD/CONTRIBUTING.md>`__.

Contact
-------

For questions, contact `Martin Poinsinet de Sivry-Houle <mailto:martin.poinsinet.de.sivry@gmail.com?subject=DeepPeak>`__.

License
-------

See the `DeepPeak license <https://github.com/MartinPdeS/DeepPeak/blob/HEAD/LICENSE>`__ for terms of use.

.. |mps-python| image:: https://img.shields.io/pypi/pyversions/deeppeak.svg?style=flat&labelColor=282D35&logoColor=white&label=Python&logo=python&color=505E70
   :alt: Supported Python versions
   :target: https://pypi.org/project/deeppeak/

.. |mps-pypi| image:: https://img.shields.io/pypi/v/deeppeak.svg?style=flat&labelColor=282D35&logoColor=white&label=PyPI&logo=pypi&color=23679C
   :alt: PyPI version
   :target: https://pypi.org/project/deeppeak/

.. |mps-downloads| image:: https://img.shields.io/pypi/dm/deeppeak.svg?style=flat&labelColor=282D35&logoColor=white&label=PyPI+stats&logo=simpleanalytics&color=23679C
   :alt: Monthly PyPI downloads
   :target: https://pypistats.org/packages/deeppeak

.. |mps-pypi-release| image:: https://img.shields.io/badge/dynamic/xml?url=https%3A%2F%2Fpypi.org%2Frss%2Fproject%2Fdeeppeak%2Freleases.xml&query=substring%28%2Frss%2Fchannel%2Fitem%5B1%5D%2FpubDate%2C+6%2C+11%29&style=flat&labelColor=282D35&logoColor=white&label=PyPI+release&logo=pypi&color=23679C
   :alt: Latest PyPI release date
   :target: https://pypi.org/project/deeppeak/#history

.. |mps-docs| image:: https://img.shields.io/github/actions/workflow/status/MartinPdeS/DeepPeak/deploy_documentation.yml?style=flat&labelColor=282D35&logoColor=white&label=Docs&logo=readthedocs
   :alt: Documentation
   :target: https://martinpdes.github.io/DeepPeak/

.. |mps-ci| image:: https://img.shields.io/github/actions/workflow/status/MartinPdeS/DeepPeak/tests.yml?style=flat&labelColor=282D35&logoColor=white&label=Tests&logo=githubactions
   :alt: Tests
   :target: https://github.com/MartinPdeS/DeepPeak/actions/workflows/tests.yml

.. |mps-coverage| image:: https://img.shields.io/badge/dynamic/xml?url=https%3A%2F%2Fraw.githubusercontent.com%2FMartinPdeS%2FDeepPeak%2Fpython-coverage-comment-action-data%2Fbadge.svg&query=%28%2F%2F%2A%5Blocal-name%28%29%3D%27text%27%5D%29%5Blast%28%29%5D%2Ftext%28%29&style=flat&labelColor=282D35&logoColor=white&label=Coverage&logo=codecov&color=505E70
   :alt: Test coverage
   :target: https://htmlpreview.github.io/?https://github.com/MartinPdeS/DeepPeak/blob/python-coverage-comment-action-data/htmlcov/index.html

.. |mps-conda| image:: https://img.shields.io/conda/vn/martinpdes/deeppeak?style=flat&labelColor=282D35&logoColor=white&label=Conda&logo=anaconda&color=286A50
   :alt: Conda version
   :target: https://anaconda.org/martinpdes/deeppeak

.. |mps-conda-downloads| image:: https://img.shields.io/conda/dn/martinpdes/deeppeak?style=flat&labelColor=282D35&logoColor=white&label=Conda+total&logo=simpleanalytics&color=286A50
   :alt: Total Conda downloads
   :target: https://anaconda.org/martinpdes/deeppeak

.. |mps-conda-release| image:: https://img.shields.io/badge/dynamic/xml?url=https%3A%2F%2Fanaconda.org%2Fmartinpdes%2Fdeeppeak%2Fbadges%2Flatest_release_relative_date.svg&query=%28%2F%2F%2A%5Blocal-name%28%29%3D%27text%27%5D%29%5Blast%28%29%5D%2Ftext%28%29&style=flat&labelColor=282D35&logoColor=white&label=Conda+release&logo=anaconda&color=286A50
   :alt: Latest Conda release
   :target: https://anaconda.org/martinpdes/deeppeak

DeepPeak
========

.. image:: https://raw.githubusercontent.com/MartinPdeS/DeepPeak/HEAD/docs/images/logo.png
   :alt: DeepPeak logo
   :width: 100%

.. list-table::
   :width: 100%
   :widths: 35 65
   :header-rows: 1

   * - Badge
     - Status
   * - Python versions
     - |mps-python|
   * - Documentation
     - |mps-docs|
   * - Tests
     - |mps-ci| |mps-coverage|
   * - PyPI
     - |mps-pypi| |mps-downloads|
   * - Conda
     - |mps-conda| |mps-conda-downloads| |mps-conda-release|

Peak detection, trace analysis, and dilution-series tooling for 1D signals.

Locate peaks in noisy one-dimensional traces and compare detections with known
positions in synthetic data. Use classical detection on a single trace, then compare
its results with a trained deconvolution model.

See the `usage guide <https://github.com/MartinPdeS/DeepPeak/blob/HEAD/USAGE.rst>`__ for further examples and implementation details.
Open the `project notebook in Colab <https://colab.research.google.com/github/MartinPdeS/DeepPeak/blob/master/notebooks/wavenet_training.ipynb>`__.

Installation
------------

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

Bug reports, worked examples, and documentation corrections are welcome.
To set up a development checkout and run the tests, follow the `contributing guide <https://github.com/MartinPdeS/DeepPeak/blob/HEAD/CONTRIBUTING.md>`__.

Contact
-------

For questions, contact `Martin Poinsinet de Sivry-Houle <mailto:martin.poinsinet.de.sivry@gmail.com?subject=DeepPeak>`__.

License
-------

See the `DeepPeak license <https://github.com/MartinPdeS/DeepPeak/blob/HEAD/LICENSE>`__ for terms of use.

.. |mps-python| image:: https://img.shields.io/pypi/pyversions/deeppeak.svg
   :alt: Supported Python versions
   :target: https://pypi.org/project/deeppeak/

.. |mps-pypi| image:: https://img.shields.io/pypi/v/deeppeak.svg
   :alt: PyPI version
   :target: https://pypi.org/project/deeppeak/

.. |mps-downloads| image:: https://img.shields.io/pypi/dm/deeppeak.svg
   :alt: Monthly PyPI downloads
   :target: https://pypistats.org/packages/deeppeak

.. |mps-docs| image:: https://github.com/MartinPdeS/DeepPeak/actions/workflows/deploy_documentation.yml/badge.svg
   :alt: Documentation
   :target: https://martinpdes.github.io/DeepPeak/

.. |mps-ci| image:: https://github.com/MartinPdeS/DeepPeak/actions/workflows/tests.yml/badge.svg
   :alt: Tests
   :target: https://github.com/MartinPdeS/DeepPeak/actions/workflows/tests.yml

.. |mps-coverage| image:: https://raw.githubusercontent.com/MartinPdeS/DeepPeak/python-coverage-comment-action-data/badge.svg
   :alt: Test coverage
   :target: https://htmlpreview.github.io/?https://github.com/MartinPdeS/DeepPeak/blob/python-coverage-comment-action-data/htmlcov/index.html

.. |mps-conda| image:: https://anaconda.org/martinpdes/deeppeak/badges/version.svg
   :alt: Anaconda version
   :target: https://anaconda.org/martinpdes/deeppeak

.. |mps-conda-downloads| image:: https://anaconda.org/martinpdes/deeppeak/badges/downloads.svg
   :alt: Anaconda downloads
   :target: https://anaconda.org/martinpdes/deeppeak

.. |mps-conda-release| image:: https://anaconda.org/martinpdes/deeppeak/badges/latest_release_relative_date.svg
   :alt: Latest Anaconda release
   :target: https://anaconda.org/martinpdes/deeppeak

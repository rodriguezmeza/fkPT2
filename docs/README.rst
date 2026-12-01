fkPT2 documentation
===================

Start at `index.rst <index.rst>`_ for the full Sphinx manual.
Build with Python 3.11+ and ``python -m pip install -r docs/requirements.txt``,
then ``make -C docs html``. The root ``.readthedocs.yaml`` builds this same
manual with warnings treated as errors.

* `Public validation and release readiness <release_readiness.rst>`_
* `Internal power spectrum assessment <internal_power.rst>`_
* `OpenMP behavior <openmp.rst>`_ and `inference <inference.rst>`_
* `Reproducible numerical and analysis checks <validation.rst>`_
* `Method-specific citations <references.rst>`_: fkPT for fkPT, MGPT for
  MGPT-derived addons, both when used together.

The manual describes source capabilities. PyPI and stable documentation are
separate versioned snapshots. See the root README for installation and tests.

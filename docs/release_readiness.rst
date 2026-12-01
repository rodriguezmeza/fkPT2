Public validation and release readiness
========================================

The repository ``rodriguezmeza/fkPT2`` is public. Validation is public too.
The reviewed development tree includes work beyond the archived v0.1.0
release. Public source availability does not make an untested checkout a
validated production release. No repository visibility change is required.

Pip installation is already supported
--------------------------------------

From an authenticated or public source clone, use a virtual environment::

   python -m pip install .
   # Development mode (rebuild after native edits):
   python -m pip install -e .
   fkpt2 options=print-models
   fkpt2 options=AI-tutor --backend offline --no-chats --ask "Which papers should I cite?"

The distribution name, extension import and native command remain ``fkpt2``.
The current public PyPI release is a separate immutable snapshot. To test
unreleased code use this checkout or the wheel produced by its validation
job, rather than assuming ``pip install fkpt2`` fetches branch changes.

The ``Validate development checkout`` GitHub workflow builds the actual
checked-out sources, runs strict Sphinx, native/Python/OpenMP and analysis
checks, and prints review evidence in public logs. It does not upload packages
or local report artifacts.
``Build release wheels`` is a separate, manually dispatched backfill workflow
that intentionally builds an already published source archive; it cannot
validate new branch changes. See :doc:`publishing`.

Read the Docs
-------------

The root ``.readthedocs.yaml`` selects Python 3.13 and strict Sphinx HTML.
Import or retain the public repository in Read the Docs, enable the desired
branch/version and verify its build log. Use a development version for
unreleased work and promote a version to stable only after its tagged source
passes validation. Read the Docs account/webhook configuration is external
to this source checkout; a successful local build does not activate hosting.

.. code-block:: bash

   python -m pip install -r docs/requirements.txt
   python -m sphinx -E -a -n -W --keep-going -b html docs docs/_build/html

Release gates
-------------

#. Verify the source distribution and an installed wheel outside the checkout,
   with compilers unavailable at runtime. Include tutor/citation resources.
#. Run native regressions, Cython ownership/error/concurrency checks,
   OpenMP equality/recovery, emulator serialization/gradient tests and the
   analysis suite. Run CLASS-linked and classy-provider cases with matching
   upstream revisions; fixture agreement is not a fresh upstream comparison.
#. Measure integration refinement and emulator error in the covariance of
   the final observed vector, across the relevant prior and posterior.
   Validate scale cuts against simulations or a defensible theory-error model.
#. Reproduce real-data preparation and multiple-chain diagnostics. Preserve
   dataset hashes, window conventions, priors, seeds, burn-in, build flags,
   rank-normalized diagnostics and Monte Carlo errors.
#. Review third-party provenance and redistribution rights, especially the
   Numerical Recipes-labelled routines and any GSL-enabled artifact. Keep
   personal tutor transcripts, local paths, caches and downloaded survey
   products out of release artifacts.
#. Choose a new version before publishing changed code to PyPI/Zenodo;
   do not reuse the v0.1.0 DOI or immutable files for a changed source tree.
   Merge and tag only after the required CI checks and scientific review.

Keep completed local checks and remaining validation in a dated analysis
record. These gates describe release readiness; they do not claim all
scientific validation is complete.

fkPT2
=====

**fkPT2** predicts one-loop redshift-space power spectrum multipoles from a
linear matter power spectrum. It supports ΛCDM, Hu–Sawicki :math:`f(R)`,
Dvali–Gabadadze–Porrati (DGP) gravity, and fast Symmetron power spectra.
The FOLPSNu addon computes
power spectra for massive-neutrino cosmologies. The CLPT and Gaussian
Streaming Model addons predict real-space correlations and redshift-space
correlation multipoles.

The repository and validation are public. This development checkout includes
unreleased changes; stable documentation and PyPI releases are separate
snapshots. See :doc:`release_readiness` for release gates and :doc:`validation`
for reproducible source checks.

Use the native ``fkpt2`` executable for file-based runs, the Cython module
``fkpt2`` for NumPy workflows, or the static library ``libfkpt2.a`` for C callers.

Basic usage
-----------

Install from PyPI and run a small ΛCDM calculation with the bundled spectrum.
Matching wheels for CPython 3.9–3.15 on Linux and macOS need no compiler.
See :doc:`installation` for supported platforms and the binary-only option.

.. code-block:: bash

   python3 -m venv .venv
   source .venv/bin/activate
   python -m pip install fkpt2
   fkpt2 options=print-models
   fkpt2 Nk=12 nquadSteps=64 rootDir=Output_quick

The file ``Output_quick/rsd_multipoles.txt`` contains ``k``, ``P0``, ``P2``, and
``P4``. See :doc:`quickstart` for the same run in Python and the optional CLPT
and GSM output.

Citation
--------

Cite the fkPT paper (Rodriguez-Meza et al., 2024) for fkPT calculations
and the MGPT paper (Aviles et al., 2018) for MGPT-derived addons including
CLPT. Cite both when both methods contribute. See :doc:`references`.

.. toctree::
   :maxdepth: 2
   :caption: User guide

   overview
   installation
   quickstart
   command_line
   ai_tutor
   inputs
   class_workflow
   outputs
   models
   fkpt2-python

.. toctree::
   :maxdepth: 2
   :caption: Tutorials

   fkpt2-clpt
   fkpt2-gsm
   fkpt2-emulator
   fkpt2-folps-nu
   fkpt2-symmetron
   fkpt2-symmetron-full
   symmetron-mcmc
   perlmutter

.. toctree::
   :maxdepth: 2
   :caption: Reference

   params
   api
   fkpt2-addons
   validation
   troubleshooting
   references
   publishing

.. toctree::
   :maxdepth: 2
   :caption: Architecture, audit and release

   architecture
   internal_power
   openmp
   inference
   release_readiness
   fkpt2-wl-plan

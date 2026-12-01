Validation
==========

The tests compare the command-line and Python paths and check selected
quantities against the upstream fkPT and MGPT references.

Fourier-space regression
------------------------

Use the fkPT reference revision pinned by the GitHub Actions workflow.
The bundled example spectra in ``tests/fkpt/Input/`` come from that revision.

.. code-block:: bash

   git clone https://github.com/alejandroaviles/fkpt.git ../fkpt-reference
   git -C ../fkpt-reference checkout 6354d80a05724ce2a8c47b88720b9377c47bbdfe
   make test-fkpt FKPT_REFERENCE=../fkpt-reference

The test builds the reference in a temporary directory and compares the
linear spectrum, both kernel tables, and power multipoles for ΛCDM, F5,
and F6. It also checks parameter-file overrides, model-specific spectrum
input, and the linear ``sigma8`` normalization. The reference source
remains in its own checkout.

``make test-power-conventions`` independently checks the full-spectrum
``sigma8`` diagnostic against the analytic result for :math:`P(k)=A/k^2`,
input amplitude preservation, Legendre EFT moments, the dimensionless
``ctilde`` convention including :math:`\sigma_v^4`, and isotropic shot
noise. ``make test-cython`` repeats these checks through the Python API.

DGP and configuration-space regression
--------------------------------------

.. code-block:: bash

   make test-dgp test-clpt test-gsm

The DGP tests check growth on both branches against recorded MGPT values
and compare the four standard output tables with fkPT2 baselines. The CLPT
tests check Fourier transforms, small-separation limits, the MGPT
convolution, tidal bias, and the density counterterm. The GSM tests check
the velocity moments and multipoles, independent streaming quadrature,
the linear Kaiser limit, and the tidal and EFT responses.

Pass ``MGPT_REFERENCE=/path/to/MGPT`` to rebuild the MGPT probes used by
``test-dgp`` and ``test-clpt``. ``make test-default`` runs the Fourier-space,
DGP, and enabled CLPT, GSM, and FOLPSNu tests.

Massive-neutrino regression
---------------------------

.. code-block:: bash

   make test-folps-nu
   make test-folps-nu FOLPS_REFERENCE=/path/to/FOLPS-nu

The first command uses recorded reference tables. The second uses SciPy
and the supplied FOLPS-nu code to compute them at test time. Both check cb
growth, real-space power, and redshift-space multipoles. The Cython test
suite compares those results with the CLI and checks the growth derivative
and the one- and four-thread runs. See :doc:`fkpt2-folps-nu` for details.

Symmetron validation
--------------------

``make test-symmetron`` compares registered gravity hooks and both ODE
methods against independent fixed-step RK4 growth. It also checks GR and
pre-transition limits, spectrum normalization, convergence, parameter-file
reruns, and invalid settings. It runs in the default suite when enabled.
``make test-cython`` adds CLI/Python table comparisons, thread counts,
concurrent calls, and error recovery. See :doc:`fkpt2-symmetron` for scope.

``make test-symmetron-full`` additionally validates the canonical scalar
vertices by polynomial expansion, and full Eulerian kernels against an
independent SciPy SPT integration and analytic EdS kernels. It checks the
full loop path and nonlinear-source controls. See :doc:`fkpt2-symmetron-full`.

Interface and addon regression
------------------------------

``make test-ai-tutor`` checks local documentation retrieval, exact parameter
definitions, chat imports and provenance, PDF-cache invalidation, offline
behavior, native launch isolation, and the Ollama chat protocol. It uses
temporary fixtures and mock model replies, with no model download or network
dependency. Both ``make test`` and ``make test-default`` include it.

With Cython, setuptools, and NumPy installed, run:

.. code-block:: bash

   make test-cython test-addons

The Cython tests compare arrays with the CLI. They also exercise the
input paths, result lifetime, and solver error recovery. The addon tests
build an example model and diagnostic in isolation and check addon
selection and configuration. Use ``TEST_PYTHON=python3`` or specify the
interpreter from the environment you intend to test.

``make test-emulator`` checks dense-network inference against independent
NumPy calculations, including learned activations, PCA exports, concurrent
calls, AP remapping, covariance likelihoods, corrupt models, and checkpoint
recovery. It is included in ``test-cython`` when the addon is enabled.
Input-whitening checks compare the exported C model with an independent
NumPy rotation, including PCA reconstruction, and require normalization to
use only training rows. Explicit training designs must survive generation
and resume unchanged; a different design is rejected.
See :doc:`fkpt2-emulator` for training and scientific accuracy checks.
``make test-emulator-mcmc`` checks the complete example's sampler on a known
correlated Gaussian, its box-prior behavior, repeatability, and chain diagnostics.
It also checks cosmological/nuisance parameter routing, native CLASS and classy
dispatch, batched chain evaluation, and proposal scaling for primordial amplitudes.
Checkpoint tests require an interrupted/resumed chain to reproduce an
uninterrupted trajectory, cached densities, random-generator state and counters.
Sampling-noise tests recover a known Gaussian importance-weighting shift,
give zero paired shift for identical likelihoods, and check that block
resampling detects the larger uncertainty of autocorrelated chains.
Posterior-design tests check reproducibility, prior-box preservation and
the inclusion of samples in the outer principal-coordinate shell.

``make test-observation-operator`` tests identity AP, h-unit conversions, analytic
Legendre coupling, joint AP/window projection, exact bin averages, external
window matrices and domain rejection. To compare the fast AP geometry with
the CLASS background itself, run ``python3 tests/test_observation_operator.py
--class-dir /path/to/class_public`` with matching compiler/runtime options.
The independent CLASS probe tightens the background integration tolerance.
It covers both massless backgrounds and one thermal massive-neutrino species,
including fixed-density and fixed-mass input conventions.

``make test-survey-data`` checks measured-data ordering, bin matching,
covariance validation, transformations of both covariance axes for ``s2xi``,
fiducial/redshift consistency, window checksums, double-counted mask rejection,
finite-mock likelihood formulas and parameter priors. It also verifies that
real-data summaries do not invent an injected truth. Tests cover release-supplied
fiducial geometry, targeted training designs, direct fallback, and the public
CMASS importer applying the same documented indices on both covariance axes.
The separately downloaded Satpathy archive remains unresolved and is audited
rather than silently rebinned. The CMASS comparison uses the labelled public
PyBird container; see the emulator guide for its scope and runnable commands.

CLASS workflow regression
-------------------------

``TEST_CLASS`` controls the CLASS suite in ``make test``.

- ``TEST_CLASS=auto`` is the default. It includes the CLASS suite when
  its dependencies are available.
- ``TEST_CLASS=0`` runs the base suite only.
- ``TEST_CLASS=1`` requires the CLASS suite and reports every unavailable
  dependency before running tests.

The check looks for a readable ``libclass.a`` in ``CLASS_DIR``, an
executable at ``CLASS_BIN``, and ``classy`` importable with
``TEST_PYTHON`` and ``CLASSY_PATH``.

Run ``make test-class-selection`` to verify the mode selection and required
dependency diagnostics with temporary fixtures. Both ``make test`` and
``make test-default`` include this regression.

With the standalone CLASS executable, run ``make CLASSLIBON=0 test-class-bash``
to compare the saved spectra and fkPT2 tables from combined and CLASS-only
inputs. The test also checks direct fkPT2 reruns from the used-values file.

With ``classy`` installed, run ``make CLASSLIBON=0 test-classy-paramfile``
to check Cython combined files against the in-memory cosmology-mapping
workflow, including keyword overrides and conflicting spectrum inputs.

Run ``make test-class-python-runner`` with ``classy`` installed to compare
the direct Python runner's multipoles from combined and CLASS-only inputs.

Run ``make CLASSLIBON=1 test-class-multipoles`` to test with linked CLASS
or ``make CLASSLIBON=0 test-class-multipoles`` to test Cython, the Bash
runner, and the direct Python runner with the CLASS addon disabled.
The second command builds a separate linked C reference using the same
compiler and OpenMP settings. Both commands require the FOLPSNu addon,
the CLASS archive, the standalone CLASS executable, and ``classy``.

Run ``make test-class-multipoles-both`` to check both build modes in one
command. It runs each mode in a temporary source tree with its own
executable and Cython extension. The temporary builds enable FOLPSNu
and preserve the current build.

For each of ΛCDM and massive neutrinos, the test passes one combined
``[class]`` and ``[fkpt2]`` file to the linked C binary, Cython, the Bash
runner, and the direct Python runner. It compares ``k``, ``P0``, ``P2``,
and ``P4`` between every pair of outputs with a relative tolerance of
``2e-6`` and an absolute tolerance of ``1e-9``.

With the CLASS archive, standalone executable, and ``classy`` set up as
described in :doc:`class_workflow`, ``make test-class`` runs the isolated
multipoles regression with both ``CLASSLIBON=1`` and ``CLASSLIBON=0``.
The suite also exercises the Bash and direct Python runners, compares
CLASS spectra and fkPT2 tables for ΛCDM and massive neutrinos, and checks
that the Python solve runs in memory.

With ``CLASSLIBON=1``, run ``make CLASSLIBON=1 test-class-native``
to compare the linked addon against the Bash workflow. This test checks
ΛCDM, F5, and massive neutrinos and verifies that a linked run can use
its recorded settings again without a saved input spectrum.

Run ``make CLASSLIBON=1 test-class-paramfile`` to compare the combined
parameter file with ``classIni`` in the CLI and Cython. This test also
checks overrides, reruns from the used-values file, and input validation.
A CLASS-enabled ``make test-cython`` includes the test.

OpenMP regression
-----------------

With the Cython build dependencies installed, run:

.. code-block:: bash

   make OPENMPMACHINE=1 test-openmp

Use the compiler from your :ref:`OpenMP build <openmp-build>`. The test
compares one- and four-thread results in the CLI and Cython for ΛCDM,
F5 GSM with tidal bias and EFT, and DGP GSM with the Bulirsch–Stoer ODE
integrator. It also checks that both interfaces report a calculation
error from a worker and that the solver accepts a subsequent valid run.


Development audit and analysis checks
-------------------------------------

Run ``python scripts/run_analysis_checks.py`` for the portable offline
emulator, covariance, AP/window, sampler and Symmetron analysis checks.
Install ``.[analysis]`` for SciPy/Matplotlib; optional Cobaya, HDF5 and native
fixture checks report explicit skips if unavailable. The existing
``make test`` and ``make test-cython`` targets cover additional native and
Python regressions and are not replaced by this runner.

``scripts/audit_numerics.py`` records repeated timings, radial refinement,
input-sampling sensitivity, analytic sigma8 and core-angular parameter scope.
The core angular loop rules remain fixed at ten nodes; doubling
``ngausslegpoints`` only refines CLPT's angular setup. See :doc:`internal_power`
for parameter scope, and preserve the dated JSON and command logs to
identify what was measured. Repository and validation results are public.

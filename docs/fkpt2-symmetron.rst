Fast Symmetron power spectra
============================

For momentum-dependent nonlinear screening kernels, use
``model=SymmetronFull``; see :doc:`fkpt2-symmetron-full`.

``model=Symmetron`` computes one-loop redshift-space power multipoles with
scale-dependent Symmetron growth and the time-dependent, large-scale ΛCDM
nonlinear coefficients. It follows Morales-Navarrete and Cervantes-Cota,
`arXiv:2506.09304v3 <https://arxiv.org/abs/2506.09304v3>`_, equations
(2.18)-(2.20) and section 4.4.

Usage and parameters
--------------------

The addon is enabled by default. Build both interfaces from this checkout::

   make all fkpt2py
   ./fkpt2 model=Symmetron modelOptions="beta0=1,m0=1,a_ssb=0.5" \
      fnamePS=tests/fkpt/Input/pkl_z05.dat zout=0.5 eps=1e-8 rootDir=Output_Symmetron

``modelOptions`` holds the model-specific parameters; these are not top-level
CLI or Python keywords. Model names are case-insensitive, and option names
are case-sensitive. Omitted options use their defaults.
Set ``MODELSYMMETRONON=0`` at build time to omit the addon.

.. list-table::
   :header-rows: 1

   * - Parameter
     - Default
     - Meaning
   * - ``beta0``
     - ``1``
     - Dimensionless asymptotic coupling amplitude. Zero gives GR.
       Opposite signs give identical predictions in this approximation.
   * - ``m0``
     - ``1``
     - Positive asymptotic physical scalar mass as an inverse length in
       ``h/Mpc``, with :math:`c=1`.
   * - ``a_ssb``
     - ``0.5``
     - Symmetry-breaking scale factor, with :math:`0<a_{\rm ssb}\leq1`.
       The transition redshift is :math:`z_{\rm ssb}=a_{\rm ssb}^{-1}-1`.

All values must be finite, including :math:`2\beta_0^2`.
``beta0`` and ``m0`` are the :math:`a\to\infty` amplitudes, rather than
their values today: :math:`m(1)=m_0\sqrt{1-a_{\rm ssb}^3}`.
For a mass in :math:`{\rm Mpc}^{-1}`, divide its numerical value by ``h``.
For a mass in units of :math:`H_0/c`, multiply by :math:`1/2997.92458`
to obtain ``h/Mpc``. The asymptotic Compton length is :math:`1/m_0` in
``Mpc/h``; check mass and range conventions when translating other codes.

Parameter files use the same settings, which are recorded in used-values
output for reproducible reruns::

   model = Symmetron
   modelOptions = beta0=1,m0=1,a_ssb=0.5
   zout = 0.5
   is_PS_input_LCDM = 1

In Python:

.. code-block:: python

   import fkpt2

   result = fkpt2.compute(
       fnamePS="tests/fkpt/Input/pkl_z05.dat",
       model="Symmetron",
       modelOptions="beta0=1,m0=1,a_ssb=0.5",
       zout=0.5, Om=0.3, eps=1e-8,
   )
   k, p0, p2, p4 = result.multipoles.T

The C API accepts the same ``model`` and ``modelOptions`` strings.
Growth callbacks use read-only run state and support OpenMP. The standard
linear, loop, no-wiggle loop, and multipole tables are returned.

Equations and normalization
---------------------------

For :math:`a>a_{\rm ssb}`, define

.. math::

   s(a)=1-\left(\frac{a_{\rm ssb}}a\right)^3,\qquad
   m(a)=m_0\sqrt{s(a)},\qquad \beta(a)=\beta_0\sqrt{s(a)}.

The addon uses a flat ΛCDM background and the weak-coupling approximation
:math:`A(\phi)\simeq1`, giving

.. math::

   \mu(k,a)=1+2\beta_0^2s(a)\frac{k^2}{k^2+a^2m_0^2s(a)}.

For :math:`a\leq a_{\rm ssb}`, :math:`k=0`, or :math:`\beta_0=0`, it
returns :math:`\mu=1` explicitly, avoiding :math:`0/0` at the transition.
``m0`` is a physical mass; the :math:`a^2` factor converts its square to
comoving wavenumber units. The solver integrates

.. math::

   D''+\left(2-\frac32\Omega_m(a)\right)D'
      -\frac32\Omega_m(a)\mu(k,a)D=0,\qquad f(k,a)=D'/D,

where primes denote :math:`d/d\ln a`. Initial conditions are
:math:`D=D'=a_{\rm ini}`. For nonzero coupling, ``tauini`` must precede
:math:`\ln a_{\rm ssb}`; default ``tauini=-4`` requires
:math:`a_{\rm ssb}>e^{-4}`. Set an earlier initial time when needed.
Both ODE methods end a step at symmetry breaking before continuing.
For precision calculations, use ``eps=1e-8`` and check convergence for your
parameters and wavenumber range. The general solver default remains ``1e-4``.

Supply the input spectrum at ``zout``. Default ``is_PS_input_LCDM=1``
rescales the spectrum using

.. math::

   P_L^{\rm Sym}(k,z)=P_L^{\Lambda{\rm CDM}}(k,z)
      \left[\frac{D_{\rm Sym}(k,z)}{D_{\rm Sym}(0,z)}\right]^2.

The reference amplitude and :math:`f_0=f(0,z)` are evaluated at exactly
:math:`k=0`, even when all sampled wavenumbers have enhanced growth.
For a spectrum already computed for Symmetron, set ``is_PS_input_LCDM=0``
to avoid applying growth rescaling twice. Symmetron growth rates are
computed in either mode.

Approximation and validation
----------------------------

The nonlinear coefficients retain their ΛCDM time dependence; they are not
fixed to Einstein-de Sitter values. Linear amplitudes and rates retain
their scale dependence. This addon does not implement full screening and
anti-screening vertices :math:`M_2` and :math:`M_3`, scalar-field background
evolution, or dynamics beyond the quasi-static tracking approximation.

``clpt=true`` and ``gsm=true`` are rejected because those paths require
nonlinear displacement kernels. ``screening`` does not change this fast
model. Use ``beta0=0`` for the GR limit.

The paper's comparison with full kernels includes fitted EFT counterterms
and depends on parameter and scale choices. Its roughly one-percent
quadrupole agreement applies to :math:`k<0.17\,h/{\rm Mpc}` in the tested
configuration, rather than being a general accuracy guarantee. Recovering
GR mocks does not validate nonzero-coupling predictions against simulations.

Run native validation and, with Cython built, interface checks::

   make test-symmetron
   PYTHONPATH=python python3 tests/test_symmetron.py --python

The native probe checks actual gravity hooks and both adaptive ODE methods
against independent fixed-step RK4 growth. Tests cover zero coupling, times
before and at symmetry breaking, :math:`k=0`, scale-dependent growth,
spectrum normalization for both short- and long-range forces, direct input,
convergence, parameter-file reruns,
invalid settings, and unsupported observables. Python checks compare all
four CLI tables, thread counts, concurrent runs, and error recovery.
These are equation and integration tests; no fitted Symmetron simulation
reference is bundled.

Audit of the published z=0.5 curves
-----------------------------------

``examples/digitize_symmetron_paper.py`` extracts and digitizes the growth
panel of Fig. 3 and the absolute multipole panels of Fig. 6 in the supplied
``references/Gerardo_symmetron_2506.09304v3.pdf``. It requires ``pypdf``,
``Pillow`` and ``NumPy``. These are raster estimates with recorded pixel
uncertainties, rather than author-supplied numerical reference tables.

``examples/reproduce_symmetron_paper.py`` runs both halo samples using
:math:`\Omega_m=0.281`, :math:`\Omega_b=0.046`, :math:`h=0.697`,
:math:`n_s=0.971`, and :math:`\sigma_8(z=0)=0.848`. It takes the nuisance
parameters from Table 1 of arXiv:2012.05077v2, as specified by the Symmetron
paper, and uses the F6 values for Symmetron. It converts the table's
Legendre counterterms :math:`c_\ell` to the angular ``alpha`` parameters.
An installed standalone CLASS executable can generate the input spectrum::

   python3 examples/digitize_symmetron_paper.py
   python3 examples/reproduce_symmetron_paper.py --class-binary /path/to/class

The second script requires the native executable, Cython extension,
``NumPy``, ``SciPy`` and ``Matplotlib``. With the spectrum already generated,
omit ``--class-binary`` or supply ``--input``. Results, PNG/SVG figures,
checksums, calibrated CSVs and ``comparison_report.txt`` go under
``Output_Symmetron_paper_z05``.

Run ``examples/check_symmetron_paper.py --class-binary /path/to/class``
afterward to compare 600 versus 800 radial integration points, test denser
CLASS sampling, and save the separate EFT convention diagnostics.

The stated cosmology does not recover Fig. 3's GR growth baseline, and the
fixed nuisance values do not reproduce Fig. 6 at percent accuracy. The
monopole comparison sets stochastic terms to zero because halo number
densities are not tabulated in either supplied paper. A constant Poisson
term cannot explain quadrupole differences. The script separately checks
the paper's :math:`f(k)` IR damping prescription against native
:math:`f_0` damping, and includes an :math:`\Omega_m=0.30` growth-only
diagnostic. Neither diagnostic establishes the authors' reference inputs.
Use this audit to identify convention differences, rather than as a
simulation-accuracy benchmark for the fast addon.

``examples/audit_symmetron_conventions.py --folps-reference /path/to/FOLPS-nu``
adds an independent normalization and growth audit, compares the RSD/EFT
assembly with public FOLPS using identical loop tables, and compares full
loop calculations after supplying independently integrated MG growth to
public FOLPS. This adapter does not contain the authors' modified code.
Public FOLPS uses EdS time coefficients, whereas the fast addon retains
ΛCDM time dependence. The audit records these differences and source hashes.
The full-spectrum ``sigma8`` diagnostic corrects an earlier 1 h/Mpc
cutoff; this correction does not change the input spectrum or multipoles.

To run the separate diagnostic with :math:`\Omega_m=0.30` and the table's
:math:`c_\ell` values assigned directly to ``alpha0``, ``alpha2`` and
``alpha4``, regenerate CLASS and compute all three models with::

   python3 examples/diagnose_symmetron_om030.py --class-binary /path/to/class

The other cosmological parameters, including :math:`\sigma_8(z=0)=0.848`,
and the bias and ``ctilde`` values stay fixed. Results go into
``Output_Symmetron_Om030_direct_alpha_z05``, alongside explicit comparisons
with the original run. This is a diagnostic with altered cosmology and
counterterm assignments; it does not establish the paper's actual settings.

Fit the EFT counterterms and constant shot noise to the digitized
:math:`P_0/P_2` curves at :math:`\Omega_m=0.30` with::

   python3 examples/fit_symmetron_paper.py

This keeps biases, gravity and the CLASS input fixed. It compares separate
fits with a common F6/Symmetron EFT and shot-noise vector within each halo
bin over :math:`0.04\leq k\leq0.17\,h/{\rm Mpc}`. It retains unrestricted
fits, a nonnegative-angular-power check, and a control with the unmeasured
Legendre :math:`c_4` held fixed. Native reruns validate the affine response
templates and unchanged growth. A minimax linear program also measures
the best achievable worst fractional residual, independently of the pixel
weights. These are fits to raster curves, not statistical parameter
constraints. Results and fitted parameter CSVs go into
``Output_Symmetron_EFT_fits_Om030_z05``. Use ``--kmax-fit`` and a separate
``--output`` directory to examine dependence on the fitted range.

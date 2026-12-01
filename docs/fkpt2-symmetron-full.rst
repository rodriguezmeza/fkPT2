Full one-loop Symmetron
=======================

``model=SymmetronFull`` evolves the momentum-dependent, symmetrized Eulerian
:math:`F_2,G_2,F_3,G_3` kernels for the canonical Symmetron. It includes
quadratic scalar interactions, the cubic interaction, and successive
quadratic interactions. These kernels enter the matter and velocity
:math:`P_{22},P_{13}`, the TNS A terms, and the second-order bias integrals
for both the wiggle and no-wiggle spectra. Linear growth and input-spectrum
normalization use the same equations as :doc:`fkpt2-symmetron`.

Here "full" means full nonlinear kernels **through one-loop perturbation
theory**, under the quasi-static, tracking-minimum and weak-coupling
assumptions of Morales-Navarrete and Cervantes-Cota,
`arXiv:2506.09304v3 <https://arxiv.org/abs/2506.09304v3>`_, section 4.2,
and Aviles, Cervantes-Cota and Mota,
`arXiv:1810.02652 <https://arxiv.org/abs/1810.02652>`_, equations 5 and 13.
It uses a flat ΛCDM background, :math:`\bar A\simeq1`, and the fifth-force
potential :math:`\bar\beta\delta\phi/M_{\rm Pl}` as in that perturbative
formalism. It does not solve the time-dependent scalar background,
domain walls, or the nonperturbative field equation in dense halos.
Finite-conformal-factor corrections to the force are outside this convention.

Run the addon
--------------

The addon is enabled by default and independent of the fast addon. Build
and run from the repository root::

   make all fkpt2py
   ./fkpt2 model=SymmetronFull modelOptions="beta0=1,m0=1,a_ssb=0.5" \
      fnamePS=tests/fkpt/Input/pkl_z05.dat zout=0.5 Om=0.3 \
      Nk=60 nquadSteps=300 eps=1e-8 rootDir=Output_SymmetronFull

In Python:

.. code-block:: python

   import fkpt2

   result = fkpt2.compute(
       fnamePS="tests/fkpt/Input/pkl_z05.dat",
       model="SymmetronFull",
       modelOptions="beta0=1,m0=1,a_ssb=0.5",
       zout=0.5, Om=0.3, Nk=60, nquadSteps=300, eps=1e-8,
   )
   k, p0, p2, p4 = result.multipoles.T

The C API and parameter files accept the same names. Set
``MODELSYMMETRONFULLON=0`` at build time to omit this addon;
``MODELSYMMETRONON`` controls the fast model separately.
``options=print-models`` lists the linked models.

Parameters
-----------

.. list-table::
   :header-rows: 1

   * - Setting
     - Default
     - Meaning
   * - ``modelOptions: beta0``
     - ``1``
     - Dimensionless asymptotic coupling; either sign gives the same result.
   * - ``modelOptions: m0``
     - ``1``
     - Positive asymptotic physical mass, in ``h/Mpc``.
   * - ``modelOptions: a_ssb``
     - ``0.5``
     - Symmetry-breaking scale factor, :math:`0<a_{\rm ssb}\leq1`.
   * - ``screening``
     - ``1``
     - Multiplier of each nonlinear Klein-Gordon interaction.
       One is the physical model; zero retains modified linear gravity
       and removes nonlinear scalar sources. Values in between are diagnostic.
   * - ``Om``, ``h``, ``zout``
     - General solver defaults
     - Background cosmology, input units, and output epoch.
   * - ``tauini``, ``eps``, ``integration_method``
     - ``-4``, ``1e-4``, ``rkqs``
     - Initial :math:`\ln a`, ODE tolerance, and ``rkqs`` or ``bsstep``.
   * - ``Nk``, ``nquadSteps``, ``numberThreads``
     - General solver defaults
     - Output sampling, radial loop quadrature, and OpenMP thread count.

All physical inputs must be finite; :math:`2\beta_0^2`, :math:`m_0^2`
and :math:`1/(a_{\rm ssb}m_0)^2` must be representable. For nonzero
coupling, start before symmetry breaking:
``tauini < log(a_ssb)``. ``m0`` and ``beta0`` are asymptotic amplitudes,
not their present-day values. See the fast guide for mass-unit conversion.
``screening`` is a top-level parameter, not part of ``modelOptions``.
The quartic model fixes the time exponents to :math:`1/2`; changing them
without changing the nonlinear couplings would define a different model.

No additional independent :math:`M_2` or :math:`M_3` amplitudes are needed.
For :math:`A=1+\phi^2/(2M^2)` and
:math:`V=V_0-\mu_s^2\phi^2/2+\lambda\phi^4/4`, the supplied parameters fix

.. math::

   \mu_s^2=\frac{m_0^2}{2},\qquad
   \frac{M^2}{M_{\rm Pl}^2}
       =\frac{6\Omega_{m0}}{a_{\rm ssb}^3(2997.92458\,m_0)^2},\qquad
   \frac{\phi_0}{M_{\rm Pl}}=\beta_0\frac{M^2}{M_{\rm Pl}^2},\qquad
   \lambda=\frac{\mu_s^2}{\phi_0^2}.

Masses in the last relation must use consistent natural units. The
perturbation solver uses combinations of these quantities and does not
need an explicit Planck-mass conversion. Zero coupling is the GR limit.

Equations and numerical treatment
---------------------------------

Let :math:`s=1-(a_{\rm ssb}/a)^3`, :math:`t=1-s`,
:math:`u=\delta\phi/\phi_0` and :math:`\chi=\sqrt{s}` after the transition.
In Eulerian Fourier coordinates, the canonical quasi-static equation is

.. math::

   \left(\frac{k^2}{a^2}+m_0^2s\right)u
    =-\frac{m_0^2t}{2}\chi\delta
     -\frac{m_0^2t}{2}[\delta u]
     -\frac{3m_0^2}{2}\chi[u^2]-\frac{m_0^2}{2}[u^3].

Square brackets denote Fourier convolution. ``screening`` multiplies the
last three terms, so the successive-quadratic contribution scales as its
square. The implementation eliminates :math:`u` order by order and inserts
the resulting symmetric :math:`\gamma_2,\gamma_3` force sources into the
continuity and Euler equations. This includes the density-scalar coupling
as well as the quartic-potential terms. It does not merely add an effective
linear :math:`\mu(k,a)` to ΛCDM nonlinear kernels.

With :math:`w=-\nabla\cdot v/(aH)`, :math:`\eta=\ln a`,
:math:`B=3\Omega_m(a)/2`, and :math:`F=2-B`, the evolved equations are

.. math::

   \delta'-w=\int\alpha\,w\delta,\qquad
   w'+Fw-B\mu\delta=\int\beta\,ww
                  +\int\gamma_2\,\delta\delta
                  +\int\gamma_3\,\delta\delta\delta.

The returned velocity kernels use fkPT2's normalization :math:`G_n=w_n/f_0`,
with :math:`f_0=f(k=0,z)`. Kernel amplitudes are divided by the product of
the linear growth functions at their individual momenta. Eulerian
coordinates avoid introducing separate Lagrangian frame-lagging terms;
adding those terms here would count the coordinate transformation twice.

Universal ΛCDM time coefficients are integrated once up to symmetry
breaking. Each loop configuration then evolves its second-order or
collapsed third-order system to ``zout``. Both integrators end a step at
the transition. The internal scalar pair :math:`(p,-p)` is retained in
:math:`\gamma_3`, using a finite combination as :math:`s\to0^+`.
The matter pair vanishes. The collapsed cubic source has a finite right
limit at symmetry breaking; the post-transition integrator uses that limit.
At and before the transition, predictions use the GR equations.

Third-order kernels can pass through zero in very squeezed loop configurations.
A relative-only local error estimate can then request precision below roundoff
and shrink the time step below one floating-point spacing. Full-kernel solves
apply a per-solve roundoff floor to the error scale, using the current growing
linear amplitudes and angular geometry. Its local error-estimate floor is
:math:`64\epsilon_{\mathrm{machine}}` times the natural kernel amplitude;
ordinary nonzero kernels retain the requested relative tolerance. The equations,
gravity parameters and quadratures are unchanged. The floor is private to each
solve. A production-design UV configuration that crossed zero is included in
the independent DOP853 and both-method regression checks.

Full kernels cost more than the fast addon. Use ``eps=1e-8`` for precision
work and verify ODE and radial-quadrature convergence for the scales and
parameters of interest. The tracking approximation itself becomes delicate
near the phase transition; tighter ODE tolerances do not remove that
physical approximation. The existing IR resummation, EFT/stochastic
conventions, tidal and third-order bias basis are retained. This is not
a new gravity-dependent halo-bias prescription. CLPT and GSM are rejected
because this addon supplies Eulerian power-spectrum kernels rather than
the required displacement-kernel grids.

Validation
-----------

Install ``numpy`` and ``scipy`` for the independent reference solver, then::

   make test-symmetron-full
   PYTHONPATH=python python3 tests/test_symmetron_full.py --python

The native probe checks actual registered kernels and scalar vertices
against an independent polynomial expansion of the canonical field equation
and a generic three-mode SPT hierarchy integrated with SciPy DOP853.
Tests cover both native ODE methods, exact EdS analytic third-order kernels,
triangle exchange symmetry, collapsed-mode parity, the scalar zero mode,
transition endpoints, pre-transition epochs, zero coupling, and
``screening=0`` and intermediate source multipliers. CLI checks include ODE
tolerance convergence and radial quadrature at 180, 360 and 720 points
for the bundled spectrum.

End-to-end tests check that the loop and bias terms receive the full
kernels, while fast/full linear tables agree. They also check the GR
limit, CLI/Python tables, concurrent runs, thread counts, invalid inputs,
and recovery after errors. The native GR path has a small decaying
third-order initial-condition transient; the full addon instead initializes
the growing EdS SPT solution. The GR loop comparison therefore allows
:math:`5\times10^{-4}P_L` for :math:`P_{13}`, while checking the other loop
terms more tightly. Equation tests use the independent growing-mode
reference, not this legacy transient.

These tests validate equations, normalization, and numerical integration.
They do not establish agreement with nonlinear Symmetron simulations or
resolve the published-curve input ambiguities described in the fast guide.

Comparison with the published figures
-------------------------------------

After generating the :math:`\Omega_m=0.30` CLASS diagnostic described in
the fast guide, run::

   python3 examples/compare_symmetron_full_paper.py --threads 4

This compares ``SymmetronFull``, fast ``Symmetron``, ΛCDM and F6 at
:math:`z=0.5`. Each halo bin uses the same F6-table bias and EFT values for
all four models, assigning :math:`c_\ell` directly to ``alpha0/2/4`` as a
specified diagnostic. Shot noise is zero and no nuisance values are fitted.
The primary multipoles use the paper's :math:`f(k)` IR damping for MG;
native :math:`f_0`-IR tables are saved separately and checked by independent
RSD assembly. ``--backend-path`` can select an isolated Python extension
build; an OpenMP build is needed to use multiple threads.

Results go into ``Output_SymmetronFull_vs_fast_Om030_z05``: growth,
:math:`P_0,P_2,P_4`, paper residuals, full/fast differences, complete
native loop tables, input checksums and a comparison report. Sparse-grid
checks compare 600/800 radial points, the two ODE methods and the GR limit.
Use ``--skip-numerical-checks`` only to omit those additional calculations.
Use ``--replot`` to regenerate figures from the completed saved tables.

The overlays use calibrated raster curves from Figs. 3 and 6, not numerical
data from the authors. Fig. 6 contains fast Symmetron, so both Symmetron
predictions are compared with that same reference; it supplies no
:math:`P_4` curve. The requested cosmology and common ΛCDM nuisance values
differ from the paper's quoted settings. This comparison therefore measures
the effect of changing kernels with other inputs fixed, rather than
establishing a full reproduction or simulation validation.

Fitting EFT and constant shot noise
-----------------------------------

With the saved four-model comparison available, run::

   python3 examples/fit_symmetron_full_paper.py --threads 4

This fits ``alpha0``, ``alpha2``, ``alpha4``, ``ctilde`` and a constant
``pshotp`` to the digitized :math:`P_0,P_2` curves, keeping the F6-table
biases, cosmology, linear growth and gravity parameters fixed. The default
fit interval is :math:`0.04\leq k\leq0.17\,h/{\rm Mpc}`. The paper's
:math:`f(k)` IR prescription is primary; :math:`f_0`-IR refits are retained
as a control. NumPy, SciPy and Matplotlib are required.

Within each halo bin, the script fits each model separately, all three
pairs among Full Symmetron, fast Symmetron and F6, and one common vector
for all three. It reports least-squares residuals and global minimax bounds
on the worst fractional curve error. Uniformly resampled raster points
are correlated; these bounds are descriptive accuracy tests, not
statistical confidence levels or a likelihood-based rejection of sharing.
Full and fast Symmetron use the same published fast-Symmetron reference.

The saved Full loop tables are reused. Because fixed-bias Full and fast
Symmetron have identical linear spectra and growth, their EFT/shot-noise
responses are identical. Only the zero-nuisance loop contribution changes.
Sparse native Full runs verify the recovered zero-nuisance prediction and
representative fitted and minimax vectors; growth and loops must remain
unchanged. This avoids recomputing every full loop integral for each linear
response coefficient.

All five parameters are free with nonnegative constant shot noise. Controls
also impose nonnegative reconstructed angular power on a dense grid and
hold the unmeasured Legendre :math:`c_4` (equivalently ``alpha4``) fixed.
The report records rank and conditioning because :math:`P_0/P_2` alone
poorly determine the :math:`c_4` direction. Large cancelling counterterms
are not physical parameter measurements.

Results go into ``Output_SymmetronFull_EFT_fits_Om030_z05`` with complete
fit parameters, per-model residuals, pairwise and triple-sharing tests,
native-validation errors, fitted :math:`P_0/P_2/P_4` tables, PNG/SVG plots
and a text report. ``--backend-path`` selects an isolated extension build;
``--kmin-fit`` and ``--kmax-fit`` change the fitted interval. The preceding
comparison and earlier fast-Symmetron fits are preserved.

Refitting the linear and quadratic biases
-----------------------------------------

To free ``b1`` and ``b2`` while keeping gravity fixed, run::

   python3 examples/refit_symmetron_biases.py --stage all --threads 4

Each model fits its own two biases, including in shared-EFT fits. At every
trial point the script imposes
:math:`b_{s^2}=-4(b_1-1)/7` and
:math:`b_{3\mathrm{nl}}=32(b_1-1)/315`. Only ``alpha0``, ``alpha2``,
``alpha4``, ``ctilde`` and the constant shot term are shared between gravity
models within a halo bin. Cosmology, normalization, growth and gravity stay
fixed, with the same :math:`0.04\leq k\leq0.17\,h/{\rm Mpc}` fit range
and :math:`f(k)` IR prescription as the preceding comparison.

Co-evolution makes the zero-counterterm prediction quadratic in
:math:`b_1,b_2`. The NLO ``ctilde`` response is also quadratic in :math:`b_1`
through the Kaiser factor; it is updated rather than frozen at the original
bias. The script builds polynomial templates from native fast/F6 runs and
the saved Full loop differences, then verifies them with sparse native
Full reruns at the fitted biases and EFT values.

The baseline allows positive ``b1`` (numerical floor :math:`10^{-6}`),
unbounded ``b2`` and counterterms, and nonnegative constant shot noise.
Multiple starting points and analytic derivatives support the nonlinear
search. Angular-power consistency is checked and refined on a
:math:`129\times129` grid. Controls fix the weak ``alpha4`` direction or
allow a signed constant offset when interpreting a shot-subtracted spectrum.
The latter is a separate convention diagnostic, not nonnegative physical
white noise.

Outputs under ``Output_Symmetron_bias_EFT_fits_Om030_z05`` include individual,
pairwise and triple-sharing fits, bias and nuisance CSVs, per-fit multipoles,
residual figures, input/template hashes and native-validation errors.
``--backend-path`` selects an isolated extension build. The cached templates
avoid repeated gravity-loop integration while the biases vary.

With free biases the optimization is nonlinear. Reported minimax errors are
the best found by multistart searches and conditional linear optimization;
they are not proven global lower bounds. The fixed-bias LP bounds from the
previous analysis do not apply to this enlarged parameter space. Raster
reference curves still provide no observational covariance or confidence
test of parameter sharing.

Signed constant offsets for all three models
--------------------------------------------

To repeat every separate, pairwise and triple-sharing free-bias fit with
an unbounded signed constant, run::

   python3 examples/refit_symmetron_signed_shot.py --threads 4 --starts 24

This retains the requested :math:`\Omega_m=0.30`, fixed gravity,
co-evolution relations, model-specific ``b1,b2``, fit range and
:math:`f(k)` IR prescription above. Only the five EFT/shot coefficients
are shared within a halo bin. Both signs of ``pshotp`` are allowed in
every fit; ``alpha0shot=1`` and ``alpha2shot=0`` make it a constant
additive offset. A negative fitted value can describe a shot-subtracted
spectrum and is not a measurement of negative physical Poisson noise.

The script saves both unrestricted angular-power fits and a primary
consistency control requiring nonnegative total :math:`P(k,\mu)` on a
refined :math:`129\times129` grid. That control does not constrain the
sign of the constant offset. Multistart least-squares and best-found
minimax fits are retained. Bias and NLO responses vary during fitting;
native reruns check the resulting multipoles and unchanged linear growth.
The earlier signed Full/triple controls and the nonnegative-shot baseline
provide regression and objective-containment checks.

Results go into ``Output_Symmetron_signed_shot_freebias_Om030_z05``.
``signed_shot_residuals.png/.svg`` compares separate and all-three
least-squares residuals against the digitized paper;
``signed_shot_sharing.png/.svg`` compares the best-found minimax errors
for every pair and triple. Parameter CSVs, per-fit multipole tables,
``fit_results.json`` and ``fit_report.txt`` retain both fit policies,
input hashes and validation results. ``--replot`` redraws saved fits;
``--backend-path`` selects an isolated extension build. Cached quadratic
templates are copied from the preceding free-bias analysis, or generated
if unavailable. Existing comparison and baseline outputs are preserved.

As above, the raster points are correlated, and both Symmetron versions
target the same published fast-Symmetron curve. Shared-fit penalties and
residuals describe approximation accuracy, not statistical significance.
Nonlinear minimax searches do not establish global lower bounds.

Repeating the signed fits at the paper cosmology
------------------------------------------------

To regenerate CLASS at :math:`\Omega_m=0.281` and rebuild every model's
loop and bias responses consistently, run::

   python3 examples/prepare_symmetron_paper_cosmology.py \
       --class-binary /absolute/path/to/class --threads 4
   python3 examples/refit_symmetron_signed_shot.py \
       --input-directory Output_SymmetronFull_vs_fast_Om0281_z05 \
       --output Output_Symmetron_signed_shot_freebias_Om0281_z05 \
       --threads 4 --starts 24

Both commands accept ``--backend-path`` for an isolated extension build.
The preparation step holds :math:`\Omega_b=0.046`, :math:`h=0.697`,
:math:`n_s=0.971` and :math:`\sigma_8(z=0)=0.848` fixed. CLASS solves for
the new :math:`A_s` with :math:`\omega_{\rm cdm}=(\Omega_m-\Omega_b)h^2`,
zero massive neutrinos and ``N_ur=3.046``. It writes new linear spectra
at :math:`z=0,0.5`; it does not rescale the old cosmology's spectrum or
normalize each gravity model separately at the output redshift.
An independent top-hat integral checks the :math:`z=0` normalization.
Resolved CLASS parameters, logs and a denser-sampling control are saved
alongside new native loop tables and radial-quadrature checks.

The signed fitter reads cosmology from the input metadata, rebuilds its
quadratic templates when the spectrum or metadata changes, and applies
the same separate, pairwise and triple-sharing searches described above.
Earlier-fit regression checks are used only when both cosmology and
spectrum match. It also writes ``cosmology_comparison.csv`` against the
existing :math:`\Omega_m=0.30` signed fits when available. Earlier outputs
are preserved. Completed output directories require ``--replot`` or a
new output path to avoid overwriting the preceding calculation.

Auditing CLASS and oscillatory IR residuals
-------------------------------------------

For a denser CLASS input, an explicit BAO separation matching the paper's
quoted approximate :math:`105\,h^{-1}{\rm Mpc}`, and new signed free-bias
fits, run::

   python3 examples/prepare_symmetron_paper_cosmology.py \
       --class-binary /absolute/path/to/class --dense-input --threads 4 \
       --output Output_Symmetron_IR_audited_inputs_Om0281_z05
   python3 examples/refit_symmetron_signed_shot.py --threads 4 --starts 24 \
       --input-directory Output_Symmetron_IR_audited_inputs_Om0281_z05 \
       --output Output_Symmetron_IR_audited_fits_Om0281_z05 \
       --comparison-fits Output_Symmetron_signed_shot_freebias_Om0281_z05/fit_results.json \
       --bao-scale 105
   python3 examples/audit_symmetron_ir_residuals.py \
       --folps-reference /absolute/path/to/FOLPS-nu
   python3 tests/test_ir_resummation.py

The first three commands accept ``--backend-path``. The audit can run
``--controls-only`` while the native refits finish, then ``--resume`` to
reuse controls whose input, source and backend hashes match. Its outputs
under ``Output_Symmetron_IR_audit_Om0281_z05`` include an input/growth audit,
separate and shared signed-bias refits for IR controls, a before/after
residual figure, and a report. The main refit retains all pairwise and
triple-sharing fits and 32 sparse native checks.

The standard one-loop resummation multiplies the compensating
:math:`e^{-k^2\Sigma_{\rm tot}^2} k^2\Sigma_{\rm tot}^2 P_w` term by
:math:`(b_1+f(k)\mu^2)^2`. Public FOLPS and native fkPT2 include this
factor; printed Eq. (4.44) omits it. The new independent perturbative-order
test verifies that the standard form recovers SPT through second order in
the input power amplitude. Literal omission changes that second-order
term. ``--ir-compensation printed_eq444`` and ``none`` are explicitly
nonstandard sensitivity controls, rather than changes to the native
physical model. ``--ir-cutoff`` exposes the displacement-integral cutoff
for the comparison, while native defaults remain unchanged.

IR controls use identical original spectra and gravity loops, isolating
the growth-rate choice, BAO scale, cutoff, printed compensation and a
no-resummation limit. The audit separately checks CLASS units, physical
densities, both redshifts, independent :math:`\sigma_8` integration, the
analytic GR growth normalization, an independent MG growth solution and
Eq. (5.1)'s same-redshift power boost. It also measures the native/public
no-wiggle splitting difference. The no-wiggle split and IR cutoff define
a resummation scheme; a difference alone does not establish a code error.

These checks do not justify tuning an arbitrary damping amplitude or an
extra oscillatory correction to reproduce the raster curves. The exact
author CLASS input, no-wiggle tables and modified source are not supplied,
so a residual mismatch cannot uniquely identify which unpublished input
or prescription generated the published figure.

Shared-input comparison with public FOLPS
-----------------------------------------

``examples/compare_symmetron_folps.py`` compares fast Symmetron and F6
with a read-only public ``FOLPSnu.py`` checkout. This is different from
selecting the registered ``FOLPSNu`` massive-neutrino addon. The comparison
supplies each MG model's prepared linear power and growth-rate tables to
both implementations, replacing the public neutrino growth fit. Gravity
parameters and the CLASS spectrum remain fixed.

Build ``examples/folps_loop_probe.c`` against the same ``libfkpt2.a`` and
compiler flags as the solver. For a default non-OpenMP build, for example::

   make libfkpt2.a
   cc -O3 -std=gnu17 -DLONGINT -DADDONS \
       -Iinclude -Igeneral_libs -Igetparam -Iaddons \
       -Iaddons/addons_include -Iaddons/addons_include/include \
       -Iaddons/cmdline_defs_settings examples/folps_loop_probe.c \
       libfkpt2.a -lm -pthread -o /tmp/fkpt2-folps-loop-probe
   python3 examples/compare_symmetron_folps.py \
       --folps-reference /absolute/path/to/FOLPS-nu \
       --probe /tmp/fkpt2-folps-loop-probe --threads 1

An OpenMP library requires the matching compiler/link flags; then use
``--threads 4``. ``--backend-path`` can select an isolated extension build.
``--stage prepare``, ``fit`` and ``plot`` split the workflow; completed
preparation and fits are preserved when plotting again.

The experiment recomputes both no-wiggle loop tables with native and
public smooth spectra. Radial EdS controls retain the MG growth tables,
isolating the time-coefficient choice from loop evaluation. The public
``EdSkernels=True`` option is not used because it would remove the
scale-dependent growth. A common natural cubic sampler, :math:`f(k)` IR
prescription, :math:`105\,h^{-1}{\rm Mpc}` BAO scale, cutoff
:math:`0.4\,h/{\rm Mpc}` and 16-point multipole quadrature are supplied.
For each chosen no-wiggle spectrum, both methods use identical displacement
integrals. Changing that spectrum is a separate scheme control, including
recomputed loops and displacement integrals.

The NLO counterterm uses a common full-spectrum velocity dispersion.
Converting its convention preserves each table's original D-function
zero-lag subtraction. Independent adapter tests verify this cancellation,
the corresponding ``ctilde`` conversion and signed constant shot noise::

   python3 tests/test_folps_shared_adapter.py \
       --folps-reference /absolute/path/to/FOLPS-nu

All seven stages receive separate and shared F6/Symmetron signed-shot
free-bias fits with co-evolution. Biases remain model-specific when the
five EFT/shot coefficients are shared. Both unrestricted and nonnegative
total angular power fits are saved. The primary native/public stages
also receive best-found minimax searches. The same raster targets and
fit interval as above are retained.

Outputs under ``Output_Symmetron_FOLPS_shared_Om0281_z05`` include public
source and calculation snapshots, all raw/canonical loop tables,
quadratic templates, parameters, residuals and
``implementation_decomposition.png/.svg``. The fixed-nuisance decomposition
sums exactly from variance policy through time coefficients, matched-EdS
loop evaluation and no-wiggle splitting. The remaining loop-evaluation
difference includes numerical interpolation and finite/analytic UV-tail
treatment, so it is not labelled a native implementation error.

FFTLog 256/512-point loop controls are retained by default. To repeat the
free-bias fits on the cached higher-resolution loops, run::

   python3 examples/check_folps_shared_precision.py \
       --folps-reference /absolute/path/to/FOLPS-nu

This writes ``precision_checks.json``, a :math:`k^2P_L` projection of the
loop difference and the refined-fit parameter tables. Experimental
radial/angular probes, when present, are summarized on the same prepared
spectrum spline; they do not change registered model defaults. Agreement
with public FOLPS remains a numerical/code comparison, rather than access
to the paper authors' unpublished modified pipeline.

``examples/validate_folps_shared.py --folps-reference /path/to/FOLPS-nu``
checks fitted vectors against both the native solver and the public RSD
entry point, with the common IR callback supplied. It records agreement
at the public eight-point angular rule separately from the shared
16/32-point quadrature check. This verifies the comparison wrapper without
confusing an angular-quadrature choice with a loop-integral difference.

Common input BAO dilation and amplitude
----------------------------------------

``examples/fit_symmetron_bao.py`` tests a common change to the audited
:math:`\Omega_m=0.281` CLASS seed before computing fast Symmetron and F6
loops. It uses

.. math::

   P_{\mathrm{GR,test}}(k)=N P_{\mathrm{GR,nw}}(k)
      [1+A_w O_{\mathrm{GR}}(k/\alpha_{\mathrm{BAO}})],\qquad
   O_{\mathrm{GR}}=P_{\mathrm{GR}}/P_{\mathrm{GR,nw}}-1.

Here :math:`\alpha_{\mathrm{BAO}}>1` moves wiggle features to larger
:math:`k`. The single pair :math:`(\alpha_{\mathrm{BAO}},A_w)` is shared
across both gravity models and both halo bins. The fixed GR smooth seed
and each model's fixed MG/GR growth boost supply the full and smooth MG
spectra. The growth boost is evaluated at the original :math:`k`;
:math:`f(k)` and :math:`D(k)` do not change. The normalization :math:`N`
preserves the reference GR :math:`\sigma_8(z=0)=0.848` (within the
prepared-spectrum numerical precision). The smooth seed is not
re-filtered after changing the wiggles.

Build ``examples/folps_loop_probe.c`` as above, using
``/tmp/fkpt2-bao-loop-probe`` as its executable name. Its ``probe_full``
and ``probe_nw`` arguments replace the prepared full and smooth spectra
on their original grid, after solving the fixed-gravity growth equations.
The normal input spectrum still supplies the background/growth setup.
Run the following stages, adding ``--backend-path`` for an isolated
extension and ``--threads 1`` for a non-OpenMP build::

   python3 examples/fit_symmetron_bao.py --stage prepare
   python3 examples/fit_symmetron_bao.py --stage stabilize
   python3 examples/fit_symmetron_bao.py --stage fit
   python3 examples/fit_symmetron_bao.py --stage validate
   python3 examples/fit_symmetron_bao.py --stage plot
   python3 tests/test_bao_input.py

``--stage all`` performs the same sequence in a new output directory.
Existing completed preparation/fits are protected from accidental
replacement. The default output is
``Output_Symmetron_BAO_fits_Om0281_z05``. The native loop response uses
61 dilation nodes from 0.85 to 1.15 and amplitudes 0, 1 and 2, exploiting
the exact quadratic dependence of one-loop integrals on the input
power. Cubic interpolation in dilation is checked against fresh native
calculations at fitted and off-grid points.

The stabilization stage restores the three D-function zero-lag pieces
before interpolating loop tables. It then subtracts a common velocity
variance computed with fixed 16-point Gauss--Legendre integration on
every natural-spline interval. The same variance enters the NLO
counterterm. This removes small adaptive-integration irregularities in
the response without changing the physical subtraction or production
solver defaults. The original grid and any earlier fits are archived.

The IR scale remains :math:`105\,h^{-1}{\rm Mpc}` and its cutoff remains
:math:`0.4\,h/{\rm Mpc}`, using the common :math:`f(k)` prescription and
Kaiser-weighted compensation. Full and smooth loops and their fixed-IR
integrals respond consistently to the modified input and its
normalization. This is an input-shape test, not an Alcock--Paczynski
transformation or a change to gravity/background cosmology.

Original BAO, dilation only, amplitude only and both free receive
separate nuisance refits. For every model/halo, :math:`b_1,b_2` vary with
co-evolution for :math:`b_{s^2},b_{3\mathrm{nl}}`. The three EFT
counterterms, bias-dependent NLO coefficient and signed constant shot
noise are free. A second control shares those five nuisance values
between F6 and fast Symmetron within each halo bin. Both unrestricted
and nonnegative total angular power results are saved. No nonnegative
constraint is imposed on the shot coefficient itself.

Outputs include ``parameters.csv``, ``metrics.csv``, ``residuals.csv``,
``fit_results.json``, ``validation.json``, ``report.txt``, all fitted
multipoles, and PNG/SVG figures for separate/shared nuisance residuals
and the one-parameter BAO controls. Tests verify normalization, phase
direction, fixed growth, the analytic co-evolution response, independent
RSD assembly, and loop interpolation. Figure 6 raster targets and the
:math:`0.04\leq k\leq0.17\,h/{\rm Mpc}` fit interval are retained.
Raster points have correlated reading errors: these descriptive
multistart fits do not supply statistical confidence intervals or
establish which unpublished input generated the paper figure.

Separate BAO pairs for each gravity model
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

``examples/fit_symmetron_bao_separate.py`` relaxes the common-BAO
constraint to one dilation and wiggle amplitude for F6 and another pair
for fast Symmetron. Each model's pair remains shared across its two halo
bins. This adds two spectral parameters to the common-BAO comparison.
The script reuses the validated, stabilized loop grid from the preceding
experiment and protects its completed outputs::

   python3 examples/fit_symmetron_bao_separate.py --stage all
   python3 tests/test_bao_model_sharing.py

Use ``--common-directory`` to select the previous output directory,
``--output`` for a new destination, and ``--backend-path``/``--threads``
for the extension and native probe configuration. The ``fit``,
``validate`` and ``plot`` stages can also be run separately. The default
output directory is
``Output_Symmetron_BAO_separate_models_Om0281_z05``.

The same :math:`\Omega_m=0.281` CLASS seed, fixed MG/GR growth boosts,
co-evolution, signed shot noise, IR scale and fitting weights are used.
Each modified seed preserves the same reference GR :math:`\sigma_8`
individually. Biases, the three EFT counterterms, bias-dependent NLO
coefficient and constant shot noise are refitted. Both separate and
shared EFT/shot nuisance policies are compared with their corresponding
common-BAO fits. Unrestricted signed and nonnegative total angular
power controls are retained.

Tests verify that equal model pairs reproduce the saved common fit,
including its multipoles and residual sum. Changing F6's BAO parameters
must have exactly zero response in fast Symmetron's prediction, and vice
versa, even with shared EFT/shot coefficients. Fresh native loop/RSD
calculations also check fitted spectra, fixed growth, co-evolution and
normalization. The residual plots show common versus separate BAO fits
against the same Figure 6 targets; parameter, metric and residual CSVs
retain both comparisons and the original BAO baseline.

These model-specific deformations test input-shape freedom. They are
phenomenological fits rather than a prediction of gravity-dependent
primordial BAO scales. The correlated raster samples do not support
statistical confidence intervals for the difference between the pairs.

Free IR variance amplitude
~~~~~~~~~~~~~~~~~~~~~~~~~~

``examples/fit_symmetron_ir_damping.py`` tests one independent
:math:`A_{\mathrm{IR}}\geq0` for F6 and one for fast Symmetron, with each
amplitude shared across its two halo bins. The definition is a multiplier
of the computed displacement variances:

.. math::

   \Sigma^2\longrightarrow A_{\mathrm{IR}}\Sigma^2,\qquad
   \delta\Sigma^2\longrightarrow A_{\mathrm{IR}}\delta\Sigma^2.

The same multiplier enters the Gaussian exponent and the Kaiser-weighted
one-loop compensation term. Thus the usual SPT limit through one-loop
order is retained for any fixed amplitude. :math:`A_{\mathrm{IR}}=1`
recovers the preceding separate-BAO fit, while zero selects unresummed
SPT. The amplitude scales variances rather than displacement lengths;
it leaves the velocity variance in the D-function subtraction and NLO
counterterm unchanged. It also leaves the growth tables, loop integrals,
CLASS spectrum normalization, IR cutoff and BAO integration scale
unchanged at fixed input BAO parameters.

The script compares a control holding the preceding separate BAO pairs
fixed with a joint refit of those pairs and the two IR amplitudes. Both
cases refit biases, EFT coefficients and signed constant shot noise
under the same co-evolution relations. The primary separate-nuisance
fits and shared EFT/shot controls retain unrestricted and nonnegative
total angular power results::

   python3 examples/fit_symmetron_ir_damping.py --stage all
   python3 tests/test_ir_damping_fit.py

Use ``--separate-bao-directory`` for the preceding model-specific BAO
fits and ``--output`` for a new destination. ``--backend-path``,
``--threads`` and ``--probe`` select the extension/probe configuration.
The ``fit``, ``validate`` and ``plot`` stages can be run independently.
The default output is ``Output_Symmetron_IR_damping_fits_Om0281_z05``.
The default search is :math:`0\leq A_{\mathrm{IR}}\leq10`; ``--ir-max``
can widen it. Any lower/upper boundary optimum is explicitly recorded
and must be interpreted as such.

No new loop grid is needed: IR amplitudes change RSD resummation of the
same prepared full and smooth loops. Validation checks the nested
:math:`A_{\mathrm{IR}}=1` limit, fresh native loops, independent RSD
multipoles/angular power, normalization, fixed growth and co-evolution.
The high-damping fits also receive a 16/32-point angular-quadrature check.
Synthetic tests cover the unresummed limit, no-wiggle invariance,
velocity-variance independence and one-loop perturbative consistency.
Output CSVs, fitted multipoles and residual plots retain the standard
IR baseline and both refits; damping-factor plots show the corresponding
Gaussian factors. The raster residual sums remain descriptive, without
statistical confidence intervals or an inference that the fitted
resummation freedom is a gravity prediction.

Residual plots ending in ``_unrestricted`` display the signed-shot
optima without angular-positivity constraints. Their total angular power
can become negative even when their monopole/quadrupole residuals are
small. The plots without that suffix retain the nonnegative-grid
control, which still allows a signed shot coefficient.

Free Gaussian FoG dispersion
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

``examples/fit_symmetron_fog.py`` tests an additional Gaussian
Finger-of-God dispersion for F6 and fast Symmetron against the preceding
separate-BAO fit. Its explicit convention is

.. math::

   P_s(k,\mu)=\exp[-k^2\mu^2\sigma_{\mathrm{FoG}}^2]
       P_{\mathrm{clustering,IR}}(k,\mu)+P_{\mathrm{shot}}.

The clustering term includes the loop, EFT and NLO terms. Signed
constant shot noise is added after damping and remains isotropic.
:math:`\sigma_{\mathrm{FoG}}` is in :math:`h^{-1}\mathrm{Mpc}`;
there is no additional growth-rate factor in this definition. If
interpreted as :math:`\sigma_{\mathrm{FoG}}=\sigma_v/(aH/h)`, its
equivalent velocity dispersion is in :math:`\mathrm{km\,s^{-1}}`.
The fit uses its variance :math:`q_{\mathrm{FoG}}=\sigma_{\mathrm{FoG}}^2`
as the nonnegative parameter, avoiding a vanishing derivative at zero.
Zero dispersion reproduces the separate-BAO baseline.

One independent dispersion per gravity model is shared across both
halo bins. Gravity, co-evolution, the reference CLASS normalization,
the standard IR amplitude and native velocity variance remain fixed.
The experiment holds the preceding BAO pairs fixed in one control and
jointly refits them in another. Biases, EFT terms and signed white noise
refit in both cases, enforcing nonnegative total angular power with
active constraint refinement on the fitting grid. Separate EFT/shot
fits and shared-per-halo nuisance controls are retained::

   python3 examples/fit_symmetron_fog.py --stage all
   python3 tests/test_fog_fit.py

Use ``--separate-bao-directory`` for the prior fits, ``--output`` for a
new destination, ``--backend-path`` and ``--probe`` for isolated builds,
and ``--threads 1`` for a non-OpenMP build. The default output is
``Output_Symmetron_FoG_fits_Om0281_z05``. The ``fit``, ``validate`` and
``plot`` stages can run independently. The default dispersion search
is :math:`0\leq\sigma_{\mathrm{FoG}}\leq20\,h^{-1}\mathrm{Mpc}`;
``--sigma-max`` changes it, and boundary optima are explicitly flagged.

Validation checks the zero-FoG nesting limit, fresh native loops,
independent damped RSD multipoles, 16/32-point angular integration,
fixed growth, co-evolution and spectrum normalization. An additional
257-by-257 grid checks angular positivity beyond the 129-by-129 fit
grid. Every native :math:`k` knot and both fit boundaries are also
checked with 1,025 angular samples, since the fitted spectrum is
piecewise linear in :math:`k`. Positivity must pass within the
:math:`2\times10^{-7}P_L` numerical tolerance. Synthetic tests verify variance derivatives, angular symmetry,
signed isotropic shot noise outside the damping factor and the
standard-IR limit. Parameter/metric/residual CSVs and residual figures
compare both FoG refits with the same separate-BAO paper targets.

This is a phenomenological FoG completion of the existing EFT model;
its leading :math:`k^2\mu^2` response overlaps counterterm freedom.
The fitted dispersion does not establish a physical velocity
distribution. Raster residual sums and multistart optima retain the
same descriptive interpretation as the preceding comparisons.

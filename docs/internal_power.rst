Internal power spectrum: capabilities and sufficiency
=====================================================

The internal native pipeline is sufficient to turn a supplied linear
spectrum into the supported one-loop observables. It does not generate a
cosmology-dependent primordial transfer function by itself. No independent
BBKS or Eisenstein-Hu transfer-spectrum generator was found in the solver.
The Hu-Eisenstein growth fit in FOLPSNu is a different operation.

What is computed internally
----------------------------

``InputPSTable`` in ``source/startrun.c`` accepts at least ten finite,
positive samples with strictly increasing wavenumber. It fits the first
and last ten samples in log-log space, extends toward approximately
``1e-5`` to ``400 h/Mpc`` and resamples onto 800 logarithmic points.
The extrapolated values are numerical support for integrals; they are not
new physical information. Natural cubic interpolation is used internally.
``nquadSteps`` cannot exceed the prepared 800-point table.

``PSLTable`` evolves the selected model's growth. With
``is_PS_input_LCDM=1`` it multiplies the seed spectrum by the squared
growth ratio relative to the model's reference large-scale mode.
With ``is_PS_input_LCDM=0`` it preserves the supplied model spectrum's
amplitude. The solver does not infer its redshift or cosmology from the
two columns and does not replace its transfer shape when ``Om`` or ``h``
is changed. Set the matching ``zout``, ``Om`` and ``h`` explicitly.

``PSLTableNW`` forms a no-wiggle spectrum using a 65536-sample discrete
sine transform of ``log10(k P(k))``, fixed transform-index cuts 120--240,
interpolation across the removed feature and a low-k splice. These are
algorithmic choices that need validation for unconventional input spectra.
The loop and RSD code combines wiggle and no-wiggle contributions for
infrared resummation. This is not an independent Boltzmann calculation.

``get_sigma8`` in ``source/kfunctions.c`` integrates the full prepared
spectrum with a spherical top-hat of radius 8 Mpc/h:

.. math::

   \sigma_8^2 = \frac{1}{2\pi^2}\int dk\,k^2 P_L(k,z)
                    \left[\frac{3(\sin 8k-8k\cos 8k)}{(8k)^3}\right]^2.

It is a diagnostic at ``zout``, not an amplitude parameter used to
renormalize every input. The full prepared integration interval matters.

When it is sufficient
---------------------

.. list-table::
   :header-rows: 1
   :widths: 32 68

   * - Use case
     - Assessment
   * - Fixed cosmology, bias and EFT variation
     - A trusted fixed linear spectrum is sufficient; check integration convergence.
   * - Modified gravity with a matching LCDM seed
     - The supported growth rescaling can be used within the chosen model's
       background, weak-coupling and perturbative assumptions.
   * - Fits varying transfer-shape parameters
     - Regenerate spectra with CLASS or another validated provider for changes
       to matter/baryon densities, h, tilt, primordial amplitude or neutrino mass.
   * - FOLPSNu galaxy clustering
     - Supply cold-dark-matter-plus-baryon power at zout, with matching total
       matter fraction and mass convention. Total-matter power is not interchangeable.
   * - Small scales or stringent survey inference
     - Internal numerical agreement is necessary but does not establish a
       theory-error budget or validity against simulations.

Angular-resolution limitation
-----------------------------

The fkPT core in ``source/kfunctions.c`` currently fixes both angular loop
rules at ten nodes (``Nx=10`` and ``nGL=10``). ``ngausslegpoints`` configures
the separate CLPT kernel setup; increasing it does not refine the core fkPT
angular loops. The dated audit measures this distinction explicitly. Radial
refinement alone therefore cannot certify full multidimensional convergence.
The final RSD projection also uses a fixed 16-node angular rule. ``epsquad``
is a validated legacy setup parameter; it is not an adaptive error target
for the core trapezoid3 loops.
A future configurable core-angular rule should preserve ten as the regression
default and add independent refinement tests before changing production defaults.

Recommended acceptance test
---------------------------

Check the input range and sampling, sigma8 and growth conventions, then
refine radial/angular quadratures, ODE accuracy and output interpolation.
Vary endpoint coverage independently. Compare the final observed vector,
after AP and window transformations, with a numerical reference using
``delta_chi2 = delta_m.T @ C_inverse @ delta_m``. Avoid fractional errors
near a multipole zero crossing. Select the allowable numerical and emulator
error budget for the particular data covariance before production inference.
Run ``scripts/audit_numerics.py`` to measure these checks on your checkout.

Emulator and MCMC analysis contract
===================================

Training and native inference
-----------------------------

``fkpt2_emulator`` provides offline NumPy training and export; the portable
``FKPT2NN`` version-1 format stores float64 weights, normalization, bounds,
activation/target transforms and JSON provenance. C performs prediction
without Python, BLAS, GSL or solver-global state. Optional PCA reconstruction
and input whitening are folded into weights. ReLU, tanh, logistic and gated
hidden activations are supported; the final layer is affine.

The native loader checks dimensions, finite weights, positive scales,
unique parameter names, layer continuity, file size (600 MB limit),
64-million stored scalar budget, valid output layout and trailing data.
Bounds are inclusive; nonfinite inputs and extrapolation are rejected.
This validates a file's structure, not its predictive accuracy. The header's
JSON is provenance, not authenticated evidence of accuracy.

``fkpt2.Emulator`` owns immutable weights and supplies a private workspace
per prediction call. ``fkpt2_hmc.GradientEmulator`` exposes the native reverse
vector-Jacobian product through ctypes. Kinks of ReLU or clamped targets
have the documented zero-derivative convention. Gradient checks must cover
normalization, inverse transforms, whitening and any PCA folding.

Scientific validation gates
---------------------------

``fkpt2_inference`` supports LCDM GSM and fast/full Symmetron power inference.
It fingerprints physics settings, input data and numerical implementation,
uses independent Latin-hypercube validation points, measures covariance-
weighted prediction errors and likelihood changes, and refines the solver
at one reference point. A failed validation rerun invalidates the old gate.
The emulator backend requires a passing, current ``validation.json`` and
matching model hash and parameter order.

A passing finite holdout does not bound the supremum error over the prior
or demonstrate posterior accuracy. Numerical refinement at one point must
be extended to posterior bulk and tails, physical boundaries and the
symmetry-breaking transition. Changes in data, window, code, domain or
observable require revalidation. Architecture-specific binaries can differ
for portable training data, but the destination must validate its local build.

Observed-space likelihoods
--------------------------

Use the supplied estimator, redshift, units, ordering, covariance and window
as a matched bundle. Configuration-space operations include AP remapping,
window mixing and radial averaging. Fourier-space Symmetron uses the release
discrete matrix ``W[a,l,k,p]`` after AP remapping; that matrix already includes
its momentum integration weights. Do not multiply by dp twice. Predicting
P0/P2 still requires the true P4 where the window mixes it into observed bins.
The spectrum grid must cover the complete AP-remapped window support.

For residual ``r`` and covariance ``C``, Gaussian log likelihoods use
``-0.5 * r.T @ C_inverse @ r``. Fixed-covariance normalizations may be
omitted for parameter estimation; they matter for evidence or varying C.
Hartlap precision rescaling and the Sellentin-Heavens finite-mock likelihood
are alternative explicit policies. Do not combine a pre-corrected covariance
with another correction. Positive-definite covariance and sufficient mock
counts are required by the corresponding policy.

MCMC target and convergence
---------------------------

The example random-walk Metropolis sampler keeps rejected states and freezes
a symmetric proposal. Its basic split R-hat / ESS diagnostics are explicitly
unranked. Use rank-normalized folded R-hat, bulk/tail ESS and Monte Carlo
standard errors for production conclusions. A fixed maximum chain length
or Cobaya stopping event is not itself scientific validation.

HMC and slice-NUTS use reversible native-emulator gradients with bounded
log/log1p and logit coordinates, full-prior support, whitening and the exact
Jacobian contribution. Warmup adapts the step size, which is frozen for
retained sampling. Diagnostics include divergences, depth limits and energy
errors. Retain repeated states and discard warmup.

A surrogate-only likelihood targets the surrogate posterior. The optional
outer Metropolis correction targets the supplied endpoint density if the
proposal kernel is reversible with respect to its surrogate density.
A hybrid that uses native calls only outside a trained region still targets
a hybrid posterior. To target the native posterior, evaluate the native
endpoint density wherever the correction requires it. Delayed acceptance
can be exact only when its second stage uses the native likelihood ratio;
posterior spot checks alone do not make surrogate-only chains exact.

See :doc:`fkpt2-emulator`, :doc:`symmetron-mcmc` and :doc:`perlmutter`
for runnable workflows, validation results and limits.

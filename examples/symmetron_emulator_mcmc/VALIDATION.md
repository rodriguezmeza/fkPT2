# Local verification — 2026-11-27

Verified with the source-built CPython 3.12 extension and the pinned local
Perlmutter environment. Both native Symmetron addons are linked.

* `tests/test_perlmutter.py`: 16 tests passed.
* `tests/test_symmetron_mcmc.py`: 8 tests passed.
* `tests/test_survey_data.py`: 13 tests passed.
* `tests/test_observation_operator.py`: 8 tests ran, 1 optional check skipped.
* Updated `hpc/perlmutter/smoke.py`: both GR-limit checks, C emulator runtime
  and the 24 workflow tests passed. Full uses its existing GR regression
  tolerance, accounting for the legacy displacement initial-condition transient.
* Python syntax and Slurm shell syntax checks passed.
* All six DESI originals matched the checked-in SHA256 manifest, and all
  six converted successfully. CMASS preparation also passed its existing
  release checksum. Repeating preparation preserved the prepared bundles.
* DESI fiducial H and D_M agreed with CLASS at all six sample redshifts;
  maximum relative distance difference was approximately 2.2e−9.
* Reduced-resolution nonzero-coupling predictions were finite for both
  models on CMASS and DESI LRG1. These used Nk=16, nquadSteps=36 and are
  numerical plumbing checks, not science predictions.

The complete generate → train → validate → Cobaya → GetDist/plots → native
posterior-check sequence passed for each of the four default studies:

| Study | Numerical refinement chi2 | Fresh emulator gate | Posterior native check |
| --- | ---: | --- | --- |
| CMASS fast | 1.9001e−4 | passed | passed |
| CMASS Full | 1.9009e−4 | passed | passed |
| DESI LRG1 fast | 9.3281e−5 | passed | passed |
| DESI LRG1 Full | 9.3292e−5 | passed | passed |

These short tests fit **only residual shot noise in [−1,1] at beta0=0**,
with fixed cosmology and biases, 24 training targets, 8 fresh validation
points, 30 accepted Cobaya samples and 4 weighted posterior checks.
They retained chi2 limits of 0.1 for emulator error and 0.01 for numerical
refinement, plus the 0.2 absolute log-likelihood-shift limit. The maximum
posterior log-likelihood shift was below 1.6e−4. They verify the complete
software path, including Full dispatch; they do not validate a trained
emulator at nonzero coupling or over the 12-dimensional production domain.

The local test artifacts and full machine-readable reports are under
`work/symmetron_mcmc/smoke/`, including `results.json`, the native training
targets, model files, chains, plots and posterior-check arrays. Reproduce
the same checks after preparing the data with:

```bash
python examples/symmetron_emulator_mcmc/smoke.py
```

This writes a fresh `work/symmetron_smoke/` directory. Use another `--work`
path for subsequent runs. The earlier local invocation used equivalent
settings in its isolated work directory.

The smoke checks above preceded the production execution below. They do not
establish production emulator accuracy or posterior convergence. The 14
production configurations remain separate and retain 128-point validation.

## Production execution started on this Mac

The requested seven independent samples (CMASS plus all six DESI bins), each
with both models, are running under `work/symmetron_production_20261127`.
All seven fast designs completed their 8192 native targets. Each network used
6828 training, 682 validation and 682 held-out test rows. All seven failed the
independent global emulator accuracy gate after the capacity refinements,
while their reference native numerical checks passed. The failed validation
reports and previous execution summary are preserved. The controllers use
six generation workers per model and two training BLAS threads.

mpi4py 4.1.2 was built against local Open MPI 5.0.8. Four-rank communication
and a separate four-chain, 40-accepted-steps-per-chain sampling check passed.
Its low ESS correctly failed the production convergence criterion; these are
integration-test chains, not observational constraints. Six statistical
report tests passed, including rejection-weight restoration, independent
Gaussian chains, separated modes, slow mixing and balanced-population quantiles.

An initial full-model target exposed stepsize underflow when a UV third-order
kernel crossed zero. A private full-model build now bounds the local absolute
error by roundoff in the natural growing-mode amplitude. Its independent
polynomial/SPT reference tests, both ODE methods, GR limits, CLI/Python,
concurrency and recovery checks passed. The fast-model regression suite also
passed with the changed native code. The original fast execution retains its
unchanged runtime and training targets.

For the failing prior point, old versus fixed calculations on the computable
Nk=16, nquadSteps=36 grid differed by chi2=1.06e−18. Fixed RK versus
Bulirsch–Stoer calculations at Nk=600, nquadSteps=36 differed by
chi2=2.02e−9 and abs(delta log L)=3.53e−4. The original failing point also
completed with the fixed build at the production Nk=600, nquadSteps=300
resolution. Production numerical/holdout validation is still mandatory.

The original and corrected full-model runtime/preflight records are retained.
The full queue uses `runtime-full-fixed`; the fast queue uses `runtime`.
Comparison reports verify each study in its own frozen runtime before combining
the posterior statistics. The monitor writes `live-status.txt/.json` and,
as studies finish, verified constraints, posterior overlays and convergence
plots under `comparison/` and each study directory.

Production posterior constraints and convergence diagnostics are not yet
available. Simulation calibration and Perlmutter/Cray MPI execution have not
been performed.

## Native-corrected recovery on 28 November 2026

The seven accuracy failures shared the same issue: an insufficiently accurate
network over the broad 12-dimensional prior box. Production now supports
`--sampler native-corrected`: a fixed reversible surrogate subchain supplies
proposals, followed by the native likelihood correction. Ordinary native MH
is used during discarded burn-in and as a fixed 10% mixture afterwards.
The emulator gates remain failed; no accuracy limits or physical priors were
relaxed. Native-target sampling has its own manifest and chain prefix.

Four sampler tests passed: exact finite-state detailed balance for subchains
of lengths 1/4/12, recovery of a Gaussian native target from a deliberately
shifted/broadened surrogate, rejection of invalid ratios, and actual Cobaya
native-likelihood/rejection-weight recording with lossless 17-digit output.
The eight workflow/data tests and six weighted-report tests also passed.

A separate four-rank real CMASS test completed 40 accepted steps per chain.
A second full-precision check completed 20 per chain; independent native
reconstruction at 16 weighted points reproduced every stored log posterior
with maximum absolute difference 0.0. Reporting correctly retained
`emulator_validation_passed=false`, `posterior_native_check_passed=true` and
`ready_for_interpretation=false` for those short integration chains. They
are not production posteriors or evidence of observational convergence.

Both production controllers were restarted with native correction. Fast
CMASS entered four-chain native burn-in, with the six DESI studies queued
and their targets/weights retained. Full CMASS resumed its 8192-point design
from 3023 saved targets; its six DESI studies remain queued. Read
`work/symmetron_production_20261127/live-status.txt` for current progress.

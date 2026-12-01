# Symmetron emulator → MCMC

This workflow fits **fast `Symmetron` and one-loop `SymmetronFull`** to
**DESI DR1 RSD power multipoles and BOSS DR12 CMASS NGC power multipoles**.
Each survey/tracer/model is an independent analysis. As requested, no separate
compressed BAO likelihood is added. BAO oscillations remain in the full power
spectrum prediction. The data are pre-reconstruction RSD measurements, not
the digitized Symmetron paper curves used by the other examples.

It reuses the GSM/CMASS implementation in `fkpt2_inference`, the C `.fkem`
emulator runtime, Cobaya, GetDist and the Perlmutter environment. All commands
below run from the repository root. Use the Python environment containing
this checkout, CLASS, SciPy, h5py, Cobaya, GetDist and Matplotlib.

```mermaid
flowchart TD
  A[Public release and checksum] --> B[Matched data, covariance and full window support]
  B --> C[CLASS GR seed]
  C --> D[Native Symmetron or SymmetronFull]
  D --> E[AP and released window]
  E --> F[Resumable training targets]
  F --> G[Train observed-vector emulator]
  G --> H[Fresh native validation and numerical refinement]
  H --> I{Accuracy gate}
  I -->|pass| J[Independent Cobaya MCMC chains]
  I -->|fail| F
  J --> K[Convergence review and GetDist plots]
  K --> L[Weighted posterior native checks]
```

## Prepare the studies

For an existing source environment, rebuild the extension so both models are
available, then install the optional analysis dependencies if needed:

```bash
python -m pip install -e '.[inference]'
python -c 'import fkpt2; print(fkpt2.available_models())'
python examples/symmetron_emulator_mcmc/run.py prepare --download \
  --survey cmass desi-lrg1 --model both
```

The defaults prepare these same four studies. This checkout already has
prepared inputs and configurations for all seven samples in
`work/symmetron_mcmc/`; the reproducible public release manifest is
`examples/symmetron_emulator_mcmc/desi_dr1.json`.

| `--survey` | Measurement | Effective redshift |
| --- | --- | ---: |
| `cmass` | BOSS DR12 CMASS NGC | 0.57 |
| `desi-bgs` | BGS BRIGHT−21.5 GCcomb | 0.295364 |
| `desi-lrg1` | LRG, 0.4–0.6, GCcomb | 0.509629 |
| `desi-lrg2` | LRG, 0.6–0.8, GCcomb | 0.705796 |
| `desi-lrg3` | LRG, 0.8–1.1, GCcomb | 0.918585 |
| `desi-elg` | ELG LOPnotqso, 1.1–1.6, GCcomb | 1.317066 |
| `desi-qso` | QSO, 0.8–2.1, GCcomb | 1.490502 |

Pass any subset after `--survey`. To prepare every sample:

```bash
python examples/symmetron_emulator_mcmc/run.py prepare --download --model both \
  --survey cmass desi-bgs desi-lrg1 desi-lrg2 desi-lrg3 desi-elg desi-qso
```

`--source-dir /path/to/original/hdf5/files` reads previously downloaded files
with their original release filenames; omit `--download` for offline use.
No downloads occur during generation, training or sampling.
`--work /path/to/new/study` isolates a different scale cut, prior or numerical
configuration. Repeating preparation preserves existing identical data bytes;
different prepared inputs/configurations require a new work directory.

All samples use observed **P0 and P2**, initially
`0.02 <= k <= 0.17 h_fid/Mpc`. True P0/P2/P4 enter the released window;
input columns outside the observed cut are retained. `prepare --kmax 0.2`
in a new work directory makes a scale-cut sensitivity study, subject to
theory/numerical validation. A small observed-k cut does not remove the
window's higher-k theory contributions.

## Parameters and model assumptions

The generated `WORK/configs/SURVEY_MODEL.json` files are the analysis inputs.
By default the following 12 parameters vary, with **uniform priors in the
listed coordinates** and the same domains for both gravity models:

| Parameter | Native target | Initial prior |
| --- | --- | --- |
| `hubble` | CLASS h | 0.58–0.78 |
| `omega_b` | CLASS physical baryon density | 0.020–0.025 |
| `omega_cdm` | CLASS physical CDM density | 0.09–0.15 |
| `As` | CLASS primordial A_s | 1.2e−9–3.2e−9 |
| `beta0` | Asymptotic scalar coupling | 0–1.2 |
| `m0` | Asymptotic physical scalar mass [h/Mpc] | 0.05–1 |
| `a_ssb` | Symmetry-breaking scale factor | 0.25–0.75 |
| `bias1`, `bias2` | Eulerian b1, b2 | 0.5–3.5; −5–5 |
| `eft0`, `eft2` | alpha0, alpha2 [(Mpc/h)²] | −100–100; −150–150 |
| `shot` | Residual constant pshotp [(Mpc/h)³] | −10000–10000 |

These are exploratory analysis choices, not a reproduction of DESI's theory
or nuisance priors. In particular, A_s and m0 are uniform in linear units;
no external BBN or CMB prior is inserted. Change priors deliberately and
regenerate/retrain in a new study before claiming observational bounds.
`prepare --fixed-cosmology` instead fits eight gravity/bias/EFT parameters
at h=0.676, omega_b=0.02237, omega_cdm=0.12 and A_s=2.1e−9.
Both modes fix n_s=0.9649 and massless neutrinos; DESI's *fiducial geometry*
retains its released massive-neutrino cosmology independently of the fitted
theory cosmology.

The default bias relations are bs2=−4(b1−1)/7 and b3nl=32(b1−1)/315.
alpha4=ctilde=0; alpha0shot=1 and alpha2shot=0 make `shot` a signed constant
residual for shot-subtracted measurements. Additional supported nuisance
targets can be introduced by editing the generated configuration before
generation. Test sensitivity to the bias relations, stochastic terms,
counterterm priors and k cuts before interpreting bounds.

Each CLASS seed uses the common primordial normalization at the actual
sample redshift. `is_PS_input_LCDM=1` applies the model growth rescaling
once; it does not renormalize every gravity model to the same output sigma8.
Gravity options travel through `modelOptions`. Full uses `screening=1`;
its nonlinear scalar vertices are included through one loop under the
quasi-static, tracking-minimum and weak-coupling assumptions. Fast omits
these vertices. Neither is a nonperturbative halo-screening calculation.
When a_ssb lies after the observed epoch, the model can remain in its GR
phase; retain and inspect that prior degeneracy rather than interpreting
an unconstrained mass/transition direction as a measurement.

## Generate, train, validate and sample locally

Run these commands in a suitable compute allocation. Defaults process
CMASS and DESI LRG1 for both models, with separate datasets and emulators:

```bash
python examples/symmetron_emulator_mcmc/run.py generate --workers 8
python examples/symmetron_emulator_mcmc/run.py train
python examples/symmetron_emulator_mcmc/run.py validate --workers 8
python examples/symmetron_emulator_mcmc/run.py yaml
```

Each initial Latin-hypercube design has 8192 native targets. Training uses
three 192-unit layers; increase design density/capacity if the gates fail.
Full kernels cost more than fast kernels. Measure a small generation first
in a **separate work directory**, using `--samples 12`; changing the number
of design points changes the design and cannot resume that pilot as the
production dataset. Interrupted generation with the same design resumes
completed targets. Network training starts again from the saved dataset.

Validation requires 128 fresh prior-box points with maximum
`error^T Precision error <= 0.1` and `abs(delta log L) <= 0.2`.
A reference calculation with doubled solver/angular resolution must differ
by `chi2 <= 0.01`. The initial solver uses Nk=600, nquadSteps=300 and
eps=1e−8, covering the entire AP-remapped window support. The numerical
test at one reference point is supplemented by the posterior checks below;
it is not proof of accuracy throughout the prior or calibration to mocks.
Sampling rejects a failed/stale gate or changed model/data/implementation.
This requirement applies to sampling the emulator likelihood directly. The
native-corrected recovery method below targets the native likelihood instead.

Choose **one model and one sample per sampling job**:

```bash
python examples/symmetron_emulator_mcmc/run.py sample --survey cmass --model fast
python examples/symmetron_emulator_mcmc/run.py sample --survey cmass --model full
python examples/symmetron_emulator_mcmc/run.py sample --survey desi-lrg1 --model fast
python examples/symmetron_emulator_mcmc/run.py sample --survey desi-lrg1 --model full
```

These are serial Cobaya chains locally. The MPI jobs below run four
communicating chains. Use `--resume` for continuation; a changed posterior
target or emulator is rejected. `--backend direct` samples native predictions
with the same likelihood and priors, under a separate chain prefix.
`--max-samples 20` is only a submission/plumbing check. Production defaults
are R−1 < 0.01, confidence-bound R−1 < 0.2, a 500-sample burn-in and a cap
of 200000 accepted samples per rank. Reaching the cap does not establish
convergence. Inspect mixing, effective samples, boundaries, and stability
across chains and analysis choices.

## Perlmutter jobs

Build the destination environment with `hpc/perlmutter/bootstrap.sh` as in
[the existing cluster guide](../../docs/perlmutter.md). It now explicitly
enables both Symmetron addons. Prepare the desired studies on a login node
with access to the original files. Run the existing validation job first:

```bash
source hpc/perlmutter/env.sh
python examples/symmetron_emulator_mcmc/run.py prepare --download
sbatch -A YOUR_CPU_ACCOUNT hpc/perlmutter/validate.sbatch
```

After validation succeeds, submit independent training → validation → MCMC
job dependencies:

```bash
for survey in cmass desi-lrg1; do
  for model in fast full; do
    train_id=$(sbatch --parsable -A YOUR_CPU_ACCOUNT \
      hpc/perlmutter/symmetron-train.sbatch "$survey" "$model")
    sbatch -A YOUR_CPU_ACCOUNT --dependency="afterok:${train_id}" \
      hpc/perlmutter/symmetron-sample.sbatch "$survey" "$model"
  done
done
```

Both scripts accept `--work /absolute/path/study` after the survey/model.
Generation uses spawned workers, the emulator loads once per MPI rank,
and sampling runs in the C network runtime. MPI size and chain provenance
are checked. Do not run concurrent jobs against one study/chain prefix.
The wall times and 8192-point designs are initial settings, not measured
production-runtime or accuracy guarantees. `python hpc/perlmutter/package.py`
includes the new source workflow; `--include-analysis` additionally carries
default prepared data/configurations and saved models, excluding chains.

## Analyze and check the posterior

```bash
python examples/symmetron_emulator_mcmc/run.py analyze
python examples/symmetron_emulator_mcmc/run.py posterior-check --samples 64 --workers 8
```

These commands process the four default independent studies. Add
`--survey ... --model ... --work ...` as needed. `analyze` discards the first
30% of saved chain rows and writes GetDist marginalized summaries, triangle
plots, best saved sample parameters, and windowed P0/P2 plus residual plots.
The plotted best saved sample is not a new best-fit optimization. Diagonal
residual error bars are for display; all likelihoods use the full covariance.

`posterior-check` draws from the retained chain using its multiplicity weights,
runs fresh native predictions, and checks emulator chi2 and actual log-L
shifts with the same limits as validation. It can check samples from direct
chains using `--backend direct`, but still requires a validated emulator
for comparison. Inspect `posterior-check-BACKEND.json/.npz`. Also refine
native quadrature at posterior modes/tails and repeat scale-cut/prior controls.
A failed check calls for fresh training and chains in a new work directory;
do not reinterpret an already sampled approximate posterior as validated.

Artifacts live under:

```text
work/symmetron_mcmc/
  raw/                         checksum-pinned originals
  data/SURVEY_pk.npz            matched data/covariance/window + mapping JSON
  configs/SURVEY_MODEL.json     independent analysis inputs
  SURVEY/fast/                  targets, model, validation, chains, plots
  SURVEY/full/                  separate Full targets/model/chains/plots
```

## Data conventions and verification

See [VALIDATION.md](VALIDATION.md) for completed checks and their scope.

DESI uses the released **rotated, RIC/AMR-corrected, theta-cut** RSD-only
Gaussian likelihood products with rotation/HOD/photometric contributions
already included. Their covariance also contains release finite-mock
rescalings; **no second Hartlap/Percival factor** is applied. The release
calibration retains its reference seven-parameter assumption, even though
this exploratory model has more fitted parameters. A dedicated covariance
calibration would be needed to reproduce a different parameter-count policy.
Stored `value` is already normalized and shot-subtracted. The adapter checks
data/covariance/window bin axes and keeps the discrete window integral
weights, without extra dp weighting or a second rotation.
CMASS uses the existing checksum-pinned PyBird release and its matched mask,
with a Hartlap correction using its declared mock count. The two surveys
are never multiplied together here. Combining overlapping surveys or tracer
bins requires an explicit covariance analysis.

Sources: [DESI release documentation](https://data.desi.lbl.gov/doc/releases/dr1/vac/full-shape-bao-clustering/),
[official likelihood implementation](https://github.com/cosmodesi/desi-kp-cosmological-likelihoods/tree/main/dr1),
[lsstypes power normalization](https://github.com/adematti/lsstypes/blob/main/lsstypes/types.py),
[DESI fiducial parameters](https://github.com/cosmodesi/cosmoprimo/blob/main/cosmoprimo/data/abacus_cosmologies.csv).

Run `make test-perlmutter TEST_PYTHON=/path/to/python` to test both the
existing GSM workflow and this adapter. The tests cover released matrix
axis ordering, matched covariance selection, normalization, double-correction
rejection, physical model routing, prior domains and independent job routing.
Data preparation and reduced-resolution native evaluations are workflow
checks; they do not constitute trained production emulators or converged
Symmetron constraints.

After preparation, `python examples/symmetron_emulator_mcmc/smoke.py` exercises
generation, training, the unchanged numerical/error thresholds, a 30-accepted-
sample Cobaya chain, plots and posterior native checks for all four default
studies. It uses a one-dimensional residual shot-noise interval at beta0=0
in a separate `work/symmetron_smoke` directory. It tests the complete plumbing;
nonzero-coupling, full-domain emulators and converged observational chains
still require production runs. Use a new `--work` path to repeat it.

## Production queues and comparison diagnostics

`production.py` adds local job supervision and four-chain MPI sampling;
`report.py` compares fast/Full posteriors independently for each sample.
The current 2026-11-27 production execution uses all seven samples under
`work/symmetron_production_20261127`, with separate fast/Full controllers,
six generation workers per controller, two training BLAS threads, and four
communicating sampling ranks. No scientific prior or accuracy limit is relaxed.
Full-resolution one-loop native targets are substantially slower than fast
targets, so this execution can take days on the local machine.

For a fresh execution, prepare its inputs with `run.py prepare --work WORK`
and the desired surveys. `production.py freeze --work WORK` copies the native
extension and Python theory modules into `WORK/runtime`; subsequent jobs use
that snapshot through `PYTHONPATH=WORK/runtime`. This protects running analyses
against concurrent repository changes. Install ArviZ 0.22.0 for diagnostics
and mpi4py built against the MPI implementation used for sampling. The local
verification uses mpi4py 4.1.2 and Open MPI 5.0.8. Start one controller per model
in separate terminals, using the same frozen work directory:

```bash
PYTHONPATH=WORK/runtime python examples/symmetron_emulator_mcmc/production.py run \
  --work WORK --model fast --workers 6 --training-threads 2 --ranks 4
PYTHONPATH=WORK/runtime python examples/symmetron_emulator_mcmc/production.py run \
  --work WORK --model full --workers 6 --training-threads 2 --ranks 4
```

The default is all six DESI bins plus CMASS. Do not start duplicate controllers
for a running model/work directory. The controllers checkpoint generation,
require a native numerical preflight and emulator validation, increase network
capacity if interpolation fails, and extend chains when diagnostics require it.
Gravity starting points are independently dispersed across their full prior
ranges; cosmology and nuisance starting distributions are also broadened.
Any unresolved numerical, emulator or convergence failure is recorded under
`WORK/state` and prevents that study from being reported as ready.

```bash
python examples/symmetron_emulator_mcmc/production.py status --work WORK
PYTHONPATH=WORK/runtime python examples/symmetron_emulator_mcmc/report.py \
  --work WORK --survey cmass desi-bgs desi-lrg1 desi-lrg2 desi-lrg3 desi-elg desi-qso
```

The comparison files are `WORK/comparison/constraints.csv`, `summary.json`
and `report.txt`, with per-survey gravity/cosmology posterior overlays.
Each study also gets `convergence.json`, `convergence.png` and
`chain-traces.png`. Integer Metropolis rejection weights are expanded in
chronological order before the diagnostics; accepted rows are not treated as
equally spaced draws. The comparison reports weighted medians, central 68%/95%
intervals, mean/quantile Monte Carlo errors, and all parameter diagnostics.
Comparison intervals and overlays use the same balanced chronological tails
as the diagnostics, restoring rejection multiplicities exactly. Per-study
GetDist summaries from `run.py analyze` retain all rows after its burn cut.
Production readiness requires at least four chains, rank-normalized split
R-hat < 1.01, bulk and tail ESS >= 1000 for every fitted parameter, the unchanged
emulator accuracy gate and a fresh 64-point posterior native check.
Unconverged intervals remain explicitly flagged. Descriptive prior checks flag
central 95% intervals spanning >85% of the prior width, or approaching a prior
boundary within 1% of its width; these are heuristics rather than tests of
information gain or prior sensitivity.

These diagnostic definitions use [ArviZ rank R-hat](https://python.arviz.org/en/v0.22.0/api/generated/arviz.rhat.html)
and [bulk/tail ESS](https://python.arviz.org/en/v0.22.0/api/generated/arviz.ess.html).
Tail ESS is explicitly the minimum quantile ESS at probabilities 0.05 and
0.95; these probabilities are recorded in each diagnostic result.
The separate four-rank 40-step MPI integration test is under
`work/symmetron_production_20261127/mpi-integration-check`; it is not a production
posterior or a convergence result.

## Recovery when global emulator validation fails

The seven fast-model 8192-point designs completed, but all seven networks
failed global accuracy validation even after the 256/384-unit refinements.
Those failed gates remain recorded. An alternative production path uses the
trained network as a proposal distribution, with native-likelihood delayed
acceptance. It keeps the declared priors and the numerical accuracy gate.

```bash
python examples/symmetron_emulator_mcmc/native_recovery.py --work WORK --freeze
PYTHONPATH=WORK/runtime python examples/symmetron_emulator_mcmc/production.py run \
  --work WORK --model fast --sampler native-corrected --mpiexec /path/to/mpiexec
```

The frozen sampler runs 12 symmetric Gaussian surrogate MH steps, then
accepts the resulting proposal with the ratio
`exp[(log pi_native(y)-log pi_native(x))-(log pi_surrogate(y)-log pi_surrogate(x))]`,
capped at one. The covariance stays fixed inside each surrogate subchain.
A state-independent 10% mixture of ordinary native MH moves helps exploration
where the network is poor. Cobaya learns the outer covariance. All chain
likelihoods are native; inner states are never saved as posterior samples.
The discarded 500-accepted-step burn-in uses ordinary native MH throughout,
so the surrogate cannot obstruct descent from dispersed starting points.
The finite stuck-chain guard is 200 times the number of parameters; it does
not replace the unchanged convergence criteria.
The method follows [Christen & Fox](https://doi.org/10.1198/106186005X76983)
and the reversible-subchain construction of
[Lykkegaard et al.](https://doi.org/10.1137/22M1476770).

Corrected chains use the separate `chains/delayed` prefix, pinned sampler
hashes in `run-delayed.json`, and 17-digit floating-point text output. Reports
retain `emulator_validation_passed=false` when appropriate and explicitly label
the posterior target as `direct`. Readiness still requires four chains,
rank R-hat <1.01, bulk/tail ESS >=1000 for every parameter, and a fresh 64-point
native reconstruction audit of the stored log posteriors (`native-audit.json`).
Global NN validation and native-target MCMC convergence are distinct checks.

## Fast-model repair and emulator-only sampling

The requested fast-model repair uses `basis_joint.py`, `basis_fit.py`,
`basis_validate.py`, and `basis_repair.py`. The old failed networks and their
native-corrected chains remain separate. A queued repair is not a passed
emulator or a completed analysis. For the current campaign, inspect
`work/symmetron_production_20261127/emulator_repair/latest-status.json`;
it reconciles qualified models and analyses across the frozen repair families.

The fast likelihood has exact degree-two dependence on the local-Lagrangian
bias coordinates and linear dependence on the two EFT coordinates. Eight
coefficient vectors therefore replace the original 12-dimensional prediction
target. Shot noise is projected analytically. Training covers the same seven
cosmology/gravity coordinates and preserves every original physical prior.
The production Sobol design in `basis_design.py` interleaves independent
full-prior and active-force streams; enrichment changes only the density of
training points. Independent streams avoid the coordinate restrictions that
can result from taking periodic subsets of one Sobol sequence. The legacy
design in `basis_native.py` remains available for old artifact compatibility.

The numerical repair uses a fixed dense CLASS input grid and optional fixed
Gauss-Legendre variance quadrature (`variance_points=512`). The default
`variance_points=0` retains the legacy adaptive calculation. The original
no-wiggle prescription and physical Symmetron equations are retained. Each
dataset has a reference-point refinement check, including doubled loop,
variance, angular, and CLASS/input resolution.

Training separates the GR baseline from the MG correction, removes a known
onset factor, and fits polynomial trends with Gaussian/Matérn residual
interpolation, including Gaussian–Matérn mixtures for resolving smaller
responses without an ill-conditioned flat Gaussian kernel. Smooth growth-response features use a fixed algebraic RK4 map
as input coordinates; they require no native kernel or CLASS evaluation.
Kernel tuning and candidate selection use only the training and reserved
component-validation splits. The original production validation points are
never added to training or used for candidate selection.

The stabilized fitter uses linear response targets to avoid exponential
extrapolation from an inverse-asinh transform. Candidate selection evaluates
actual likelihood and prediction errors at 32 nuisance corners and 64 Sobol
draws within the original nuisance ranges for each reserved physical point.
The conservative nuisance error envelope remains a diagnostic. Each nuisance
response can select its own interpolation settings. Exact physical boundary
anchors stay in the fitting split; separate interior design points select
settings before the final full-corpus refit. These splits never contain the
production validation points. Final refits increase training-kernel
regularization if roundoff prevents Cholesky factorization; the serialized
model records the actual regularization. These training choices do not alter
the measurement covariance or the validation limits.

If the independent gates fail, `basis_enrich.py` can generate additional
full-prior, boundary, and strong-force targets across the entire mass range,
then merge compatible native
corpora. Merging verifies native-model/data/configuration identities and
rejects inconsistent duplicate targets. Gate points are never merged into
the training corpus. Each refinement round repeats the original gate and a
new independently seeded check; failed models remain ineligible for sampling.
Assignment of enrichment points to components and faces is randomized
independently of the Sobol row bits, so every face spans its free coordinates.

`basis_validate.py` applies the unchanged limits on 128 independent full-prior
points: maximum covariance-weighted prediction error chi-square <= 0.1,
maximum absolute actual likelihood error <= 0.2, and reference numerical
chi-square <= 0.01. A second separately seeded 128-point set must pass the
same limits. Failed gates prevent sampling. The sampler also verifies model,
data, prior, runtime, and prediction-math hashes. The batch controller waits
for all seven datasets. For a separately analyzed dataset that has already
passed both native checks, `basis_sample.py sample --independent-study`
releases that dataset alone with the same accuracy limits and fingerprints.
Use a separate immutable model directory while other emulators are refitted.
The manifest records which independent study was qualified; no likelihood
from another survey enters its posterior.

The loader also supports the reduced quadratic loop-response emulator. It
interpolates the CLASS input and native loop tables, then applies the original
no-wiggle, IR, bias, AP and window operations. Its CLASS input uses native-k
training spectra for the high-k tail instead of extrapolating outside the
common physical-k grid. The full-spectrum velocity variance remains the
original fast-model variance for both wiggle and no-wiggle loop tables.
These models pass the same two native accuracy checks before sampling.

Loop-response sampling caches the exact eight nuisance coefficients for each
physical body point and uses separate physical/nuisance proposal blocks.
This changes sampling cost, while retaining all twelve original priors and
the same likelihood. Saved production jobs resume with their frozen workflow.

The sampler checks proposal positive-definiteness in correlation units.
This avoids cancellation between A_s and shot-noise variances while retaining
the original covariance and blocked proposal. No covariance jitter or
clipping is applied; indefinite matrices still fail. The installed sampling
process records the proposal implementation checksum and leaves Cobaya's
package files untouched.

Repeated checks may reuse checksum-verified native truth cached by the exact
validation coordinates and native/data/configuration identity. Emulator
predictions and pass/fail decisions are recomputed for every candidate.
Cached validation targets remain outside the training corpus; a changed
native implementation, data identity, or point set selects a different cache.

```bash
PYTHONPATH=WORK/emulator_repair/runtime-smooth \
FKPT2_PRODUCTION_RUNTIME=WORK/emulator_repair/runtime-smooth \
python examples/symmetron_emulator_mcmc/basis_repair.py --base WORK
```

The repair controller adopts the checkpointed target generator registered in
`emulator_repair/processes.json`, trains and validates each dataset, then runs
four communicating Cobaya chains per dataset through `basis_cobaya.py`.
The production likelihood evaluates only the serialized emulator and exact
nuisance algebra; it has no native correction or fallback. Native calls are
restricted to independent validation and the post-sampling posterior audit.
Chain files use `emulator_repair/analysis/SURVEY/fast/chains/emulator`, with
`run-emulator.json` pinning their target. Resume reuses the pinned weights;
existing sampling artifacts prevent accidental model replacement.

Convergence still requires rank R-hat < 1.01 and bulk/tail ESS >= 1000 for
all parameters. Reporting follows the repaired analysis directory recorded in
the top-level controller manifest, and includes constraints only after the
accuracy, convergence, and fresh native posterior checks pass.

The 2026-11-28 production repair qualified all seven Fast emulators without
changing any prior, data vector, or accuracy limit. The last CMASS and BGS
repairs use the complete 4480-point pooled native loop corpus, the denser
12/6/24 CLASS input tensor, and component-selected quadratic loop fits
(CMASS rank 96, relative SVD cutoff 1e-10; BGS rank 64, cutoff 1e-8).
Fitting and component selection exclude production validation coordinates.
The high-k CLASS tail is interpolated in native k coordinates, and the
original full-spectrum velocity variance is restored analytically. Increasing
the loop representation and training corpus resolved the remaining likelihood
errors; passing the prediction chi-square test alone was insufficient.

| Separate RSD dataset | Original max abs(delta log L) | Fresh max abs(delta log L) |
| --- | ---: | ---: |
| BOSS CMASS NGC | 0.154373 | 0.153696 |
| DESI BGS | 0.078110 | 0.041939 |
| DESI LRG 0.4–0.6 | 0.041291 | 0.032811 |
| DESI LRG 0.6–0.8 | 0.041307 | 0.029233 |
| DESI LRG 0.8–1.1 | 0.035389 | 0.040394 |
| DESI ELG | 0.023500 | 0.044111 |
| DESI QSO | 0.083232 | 0.047834 |

Every table entry uses 128 full-prior cases; the unchanged likelihood-error
limit is 0.2. All also pass prediction chi-square <= 0.1 and reference
numerical chi-square <= 0.01. Immutable models, configs and gate reports are
pinned under `emulator_repair/loop-analyses-b/SURVEY/fast`, except QSO under
`emulator_repair/independent-analyses/desi-qso/fast`. QSO retains its already
qualified Gaussian/Matérn emulator and frozen H workflow; the other six use
the frozen `workflow-loop-20261129c`. Qualification does not imply completed
MCMC. The current execution stage is in each analysis's `execution.json`;
combined plots and `posterior-comparison.json` under
`emulator_repair/independent-analyses/comparison` include only posteriors that
pass convergence and the independent 64-case native posterior audit.

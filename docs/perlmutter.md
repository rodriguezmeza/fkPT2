# Perlmutter environments, emulators and Cobaya

For independent DESI DR1 and CMASS power-spectrum fits with both Symmetron
models, use the [Symmetron workflow](symmetron-mcmc.md) and its
[runnable guide](https://github.com/rodriguezmeza/fkPT2/blob/main/examples/symmetron_emulator_mcmc/README.md).
The original GSM and conditional fast-Symmetron examples below remain available.

The `hpc/perlmutter` workflow implements:

1. Package the current source, including uncommitted addons, into a clean archive.
2. Upload, unpack and create a destination-local Python virtual environment.
3. Compile fkPT2, its Cython module and resident C emulator; install CLASS/classy and Cobaya.
4. Import a pinned public observational release and test native/model/MPI behavior.
5. Generate exact predictions offline, train emulators in the **observed data basis**, and check independent prediction errors against the measurement covariance.
6. Submit four communicating Cobaya MCMC chains via `srun`, resume them, and inspect the results.

No Perlmutter login, allocation or credentials are assumed. The supplied Slurm
jobs must be run there to establish site-specific validation. The local tests
do not establish Cray MPI compatibility or converged observational constraints.

## The two observational examples

Both examples use the public BOSS DR12 **CMASS NGC**, z=0.57 release distributed
with PyBird, pinned to commit `e1337ef70cf6df66adb2c570c065595563aa9574`.
The original HDF5 is 16,050,656 bytes and its SHA256 is
`a58e345623aaee3167d9fa6cc657cc3d2c891e4172188f606ffbce388a45e72a`.
The importer verifies both, records the source URL and covariance indices,
and never substitutes simulated observations for missing data.
See the [release reader](https://github.com/pierrexyz/pybird/blob/e1337ef70cf6df66adb2c570c065595563aa9574/pybird/io_pb.py)
and [associated analysis](https://arxiv.org/abs/2110.07539).

| Configuration | Measurement | Sampled parameters | Fixed assumptions |
| --- | --- | --- | --- |
| `hpc/perlmutter/examples/gsm.json` | Correlation monopole/quadrupole, bin edges 30–130 Mpc/h | Lagrangian b1, b2, positive isotropic dispersion counterterm | LCDM cosmology, other CLPT/EFT terms |
| `hpc/perlmutter/examples/symmetron.json` | Power monopole/quadrupole, measured centers 0.02–0.17 h/Mpc | beta0, Eulerian b1, b2, angular alpha0/alpha2, residual shot amplitude | Cosmology, m0=0.1 h/Mpc, a_ssb=0.5, alpha4=ctilde=0; local Lagrangian tidal-bias relations |

The GSM example applies Alcock–Paczynski (AP) geometry and volume-weighted
radial bin averaging. The angular-cell Landy–Szalay xi estimator removes the
pair window: an identity pair window is the required convention, as in the
existing `SurveyData` importer. The released fiducial H and distance values
are used directly, including the conversion between model h and fiducial h.

The Symmetron example uses the supported **power spectrum** path, because
fast Symmetron explicitly rejects GSM and CLPT. It performs Fourier AP
remapping with the inverse-volume factor, then contracts the released
`mat_kp[a,l,k,p]` window with all three true multipoles (0,2,4). The matrix
already contains the p-integration weights and maps to the measured bins;
there is no additional dp factor or second bin average. This contraction
follows [PyBird's projection implementation](https://github.com/pierrexyz/pybird/blob/e1337ef70cf6df66adb2c570c065595563aa9574/pybird/projection.py).
The native k grid must cover the **entire AP-remapped window support**, not
just the fitted measured k centers. Extrapolation is rejected.

Each example selects the covariance rows in multipole-major order and uses
the release's 2048 mocks for a Hartlap precision correction. Gaussian and
Sellentin–Heavens policies are also supported by explicit configuration.
Likelihood constants independent of sampled parameters are omitted; these
likelihoods are intended for parameter estimation, not evidence comparison.

These are conditional observation fits. Fast Symmetron uses a flat LCDM
background and approximate nonlinear coefficients, without full screening
vertices. Window mixing includes contributions outside the fitted observed-k
range. Restricting measured k does not establish model accuracy for those
contributions. Simulation calibration, nuisance-model expansion, scale-cut
tests and posterior numerical checks remain necessary for publication.
See [the Symmetron implementation](fkpt2-symmetron.rst).

## Package and transfer

From the source checkout:

```bash
python3 hpc/perlmutter/package.py
scp dist/fkpt2-perlmutter.tar.gz dist/fkpt2-perlmutter.tar.gz.sha256 USER@perlmutter.nersc.gov:DESTINATION/
```

The archive is built from the explicit source-distribution manifest, so
current uncommitted source is included. It excludes virtual environments,
native binaries, build products, `.git`, private references and existing
analysis runs. It includes all required native sources, the two bundled test
spectra, these scripts and the new workflow tests. It requires local
setuptools and Cython; the bootstrap will install the complete destination
dependencies. `make package-perlmutter` invokes the same packager.

To carry data and preprocessed emulators from **this workflow**:

```bash
python3 hpc/perlmutter/package.py --include-analysis
```

This adds only prepared NPZ data under `work/perlmutter/data` and each example's
dataset/model/validation artifacts, excluding chains and other work files.
When both prepared data bundles are included, skip `prepare_data.py --download`
after unpacking; preserve their exact bytes for the saved-model checksums.
The `.fkem` format is portable; compiled virtual environments are not.
On a new architecture, run `workflow.py validate` again. Training binary
hashes may differ, but the physics configuration, data and Python workflow
must match. Sampling requires a fresh successful validation bound to the
destination binaries. Source/physics changes require regeneration.

## Bootstrap on Perlmutter

Choose project storage with sufficient quota; use scratch for large temporary
training products and preserve results in durable project storage. Do not move
an installed virtual environment or editable checkout. Recreate the environment
after moving the checkout. On a login node with network access:

```bash
sha256sum -c fkpt2-perlmutter.tar.gz.sha256
tar -xzf fkpt2-perlmutter.tar.gz
cd fkpt2-0.1.0
bash hpc/perlmutter/bootstrap.sh
source hpc/perlmutter/env.sh
python hpc/perlmutter/prepare_data.py --download
```

The bootstrap loads `PrgEnv-gnu`, `cray-mpich` and `python`, uses Python
3.11–3.13, and creates `.venv-perlmutter` without system site packages. The
top-level dependencies are pinned in `hpc/perlmutter/requirements.txt`; the
full resolved package freeze, module list and binary/source fingerprints
are written to `work/perlmutter`. A failed dependency download can be retried
by running the bootstrap again. Use the same module versions when running
jobs; consult the recorded module list if the NERSC defaults change.

fkPT2 is built with GCC, GSM, CLPT, Symmetron and the emulator enabled, no
external GSL, and OpenMP disabled by default. CLASS is installed as pinned
`classy==3.3.4.0`; it supplies linear LCDM power at the actual sample redshift.
The C CLASS addon is not required. mpi4py is built **from source** with
`MPICC="cc -shared"`, linking to Cray MPICH as recommended by
[NERSC's parallel Python guide](https://docs.nersc.gov/development/languages/python/parallel-python/).
Do not replace it with a wheel linked to another MPI.

Set `FKPT2_PYTHON` before bootstrap to select a supported base interpreter,
`FKPT2_BUILD_JOBS` to limit compilation (default 8), and `FKPT2_VENV` to select
another environment location. If setting `FKPT2_VENV`, export it in every
login shell and job as well. `FKPT2_OPENMP=1` enables native OpenMP, while the
provided workflows still use one native/BLAS thread per sampling rank or
generation worker. A pinned Python stack is distinct from the site's modules;
the actual Perlmutter module versions are recorded when bootstrap runs.

Data can also be prepared from an already downloaded original file:

```bash
python hpc/perlmutter/prepare_data.py --source /path/to/boss_dr12_2pt.h5
```

Prepared outputs are `cmass_xi.npz`, `cmass_pk.npz` and mapping audit JSONs in
`work/perlmutter/data`. No data downloads occur inside MCMC jobs.

## Validate, train and submit

Use your **CPU allocation account**, without a GPU `_g` suffix. Submit all
scripts from the unpacked project root. First run:

```bash
sbatch -A YOUR_CPU_ACCOUNT hpc/perlmutter/validate.sbatch
```

This runs native GR-limit and emulator checks, workflow/Cobaya unit tests,
GSM and Symmetron regression checks, then a two-rank MPI collective test.
Inspect the log and job exit status before continuing.

After validation succeeds, submit the two examples independently:

```bash
train_gsm=$(sbatch --parsable -A YOUR_CPU_ACCOUNT hpc/perlmutter/train.sbatch gsm)
train_sym=$(sbatch --parsable -A YOUR_CPU_ACCOUNT hpc/perlmutter/train.sbatch symmetron)
sbatch -A YOUR_CPU_ACCOUNT --dependency=afterok:${train_gsm} hpc/perlmutter/sample.sbatch gsm
sbatch -A YOUR_CPU_ACCOUNT --dependency=afterok:${train_sym} hpc/perlmutter/sample.sbatch symmetron
```

Training uses a regular CPU allocation and multiple spawned processes to
produce exact observed targets; it then fits one dense network per observed
multipole and validates fresh predictions. Sampling uses the shared CPU QOS,
four ranks, two hardware threads per rank and one numerical thread. This
follows [NERSC's CPU allocation examples](https://docs.nersc.gov/jobs/examples/).
No GPU is requested. The training sizes, wall times and worker counts are
starting values; measure performance and adjust for your allocation.

The generation checkpoint is atomic and resumable. Re-running an interrupted
training job resumes identical completed targets; a changed solver, data,
physics configuration or design requires a new output directory. Network fitting
restarts from its saved dataset rather than an optimizer checkpoint.
`FKPT2_GENERATION_WORKERS` bounds generation processes (default: allocated
logical CPUs / 2); `FKPT2_TRAIN_THREADS` bounds the training BLAS pool (default 8).

The same stages can be run individually in an appropriate compute allocation:

```bash
python hpc/perlmutter/workflow.py generate gsm --workers 8
python hpc/perlmutter/workflow.py train gsm
python hpc/perlmutter/workflow.py validate gsm
python hpc/perlmutter/workflow.py yaml gsm
# repeat with symmetron
```

`--config /absolute/path/custom.json` and `--work /absolute/path/run-directory`
support separate studies. Prepared data must be under that work directory's
`data/`. Both batch scripts forward these options after the example name.

## Accuracy gate and inference behavior

Training splits are disjoint. In addition to the network's test split,
`validate` evaluates at least 64 fresh Latin-hypercube points that are checked
against the training design. The default requirement is
`max[(prediction-exact)^T Precision (prediction-exact)] <= 0.1` in the measured
data basis. The maximum absolute log-likelihood shift must also be at most
0.2. A refined exact calculation at the reference point must differ by
`chi2 <= 0.01`. Refinement doubles applicable loop, angular, radial and grid
resolution settings. This is a numerical diagnostic at one point, not a
proof of convergence throughout the posterior or a theory-accuracy guarantee.

`validation.json` is invalidated before every validation attempt, even if the
rerun later crashes. The gate binds configuration, data, model and implementation
checksums. Sampler tuning and network-capacity changes preserve exact targets;
changing a prior bound, theory setting or data file invalidates them. Changed
validation limits require fresh validation. Any failed gate, changed weight file or stale validation blocks
emulator sampling. A new native build requires fresh validation. `validate`
returns a failing exit status when limits are exceeded, preventing dependent
Slurm jobs from starting. Inspect `validation.npz` and `validation.json`,
increase training samples/network capacity or refine native quadratures,
then rerun the affected stages. Default training sizes are not a guarantee
that a particular model passes.

Both emulators store **observed vectors**, including AP and the correct
estimator/window treatment. A chain loads one `.fkem` per rank and evaluates
the existing C network runtime, without a fresh CLASS/GSM/loop calculation.
Uniform priors are declared once in Cobaya; they are not inserted a second
time in the likelihood. Each simple Cobaya parameter maps explicitly to a
CLASS parameter (`class.NAME`), an fkPT2 nuisance parameter, or a Symmetron
option (`symmetron.beta0`, `symmetron.m0`, `symmetron.a_ssb`). The latter are
serialized into the supported `modelOptions` string, not sent as unsupported
top-level solver keywords. Editing priors or adding parameters changes the
training domain and requires a new model and validation.

To check the exact posterior with the same data/operator and priors:

```bash
sbatch -A YOUR_CPU_ACCOUNT hpc/perlmutter/sample.sbatch gsm --backend direct
sbatch -A YOUR_CPU_ACCOUNT hpc/perlmutter/sample.sbatch symmetron --backend direct
```

These chains cost much more and use separate output prefixes. They do not
need an emulator gate, but still require adequate theory/numerical validation.

## Resume and inspect chains

Cobaya writes its standard text chains, progress, covariance and checkpoint
files to `work/perlmutter/EXAMPLE/chains/emulator*` (or `direct*`). It controls
MPI communication and proposal adaptation. The wrapper verifies that the
MPI communicator size matches the requested Slurm ranks, so multiple
independent serial writers cannot silently share a chain prefix. See
[Cobaya's external likelihood interface](https://cobaya.readthedocs.io/en/latest/likelihoods.html)
and [MCMC documentation](https://cobaya.readthedocs.io/en/latest/sampler_mcmc.html).

Run provenance also binds the chain to the data, native implementation,
theory settings, prior domain and emulator weights. Resume is rejected when
any of these change; use a new study directory instead of mixing posterior
targets in one chain. Sampler tuning and increasing `--max-samples` preserve
the target and can be changed on resume.

```bash
sbatch -A YOUR_CPU_ACCOUNT hpc/perlmutter/sample.sbatch gsm --resume
python hpc/perlmutter/workflow.py analyze gsm
python hpc/perlmutter/workflow.py analyze symmetron
```

For a short submission test, append `--max-samples 20`; burn-in still comes
from the configuration. Short chains and reaching `max_samples` do not prove
convergence. Check the Cobaya progress R-1 values, parameter mixing, effective
sample sizes and stability across priors/scale cuts. `analyze` uses GetDist,
discards the first 30% of saved samples and prints/writes marginalized summaries;
it does not certify convergence. The default production cap is 200000 accepted
samples per rank, with R-1 stopping criteria 0.01 and 0.2 for confidence bounds.
Do not run two jobs concurrently against the same output prefix.

## Local serial testing

```bash
FKPT2_LOCAL=1 FKPT2_PYTHON=python3.12 bash hpc/perlmutter/bootstrap.sh
export FKPT2_LOCAL=1
source hpc/perlmutter/env.sh
python hpc/perlmutter/smoke.py
make test-perlmutter TEST_PYTHON="$FKPT2_VENV/bin/python"
```

Local mode skips NERSC modules and mpi4py; it tests the pinned environment and
serial adapter only. It does not emulate Slurm or Cray MPI. A system `classy`
installation compiled with a different C++ runtime may fail to import; the
project environment builds its own pinned copy and prevents system packages
from leaking into the run.

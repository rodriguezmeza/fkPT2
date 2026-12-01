# Neural-network GSM emulator

The `emulator` addon evaluates trained dense networks in C, using only the
standard C library and `libm`. Load a model once, then reuse it throughout an
MCMC chain. Inference bypasses `fkpt2.compute`, CLASS, the Fourier loops, CLPT,
and the streaming quadrature. Independent scratch buffers permit concurrent
predictions from the same immutable model.

The offline tools generate GSM training data, train one network per multipole
at a fixed redshift, and export portable weights. Training uses NumPy; inference
does not require a Python interpreter or a machine-learning library.

The implementation follows the dense-network strategy in
[Ramirez et al., arXiv:2310.17834, section 4](https://arxiv.org/abs/2310.17834)
and the saved-model transformations in
[3ptWL-mod](https://github.com/sadirs/3ptWL-mod). The C addon supports the paper's
learned activation

```text
a(x) = [gamma + (1 - gamma) sigmoid(beta x)] x
```

as well as ReLU, tanh, logistic, and identity activations. Output normalization
supports inverse arcsinh, linear, and positive log10 transforms. For upstream
single-network models, export folds PCA reconstruction into the final affine
layer. WLCF exports remain general vectors; their angular 3PCF predictions
cannot be used as GSM correlation multipoles.

No published GSM weights or observational data are bundled. An emulator must
be trained for the chosen cosmology, gravity model, redshift, bias/EFT ranges,
separation grid, and numerical settings. The paper's published accuracy does
not transfer automatically to a newly trained model.

## Build and use

From the repository root:

```sh
make -j4 all fkpt2-emulate fkpt2py
export PYTHONPATH="$PWD/python${PYTHONPATH:+:$PYTHONPATH}"
```

The addon is compiled by default. `EMULATORON=0` or `ADDONSON=0` omits it;
the Python module remains importable and reports that inference is disabled.
The emulator is independent of `GSMON` and `CLPTON` at inference time. Both
GSM and CLPT are required when generating new GSM training data.

```python
import fkpt2

emu = fkpt2.Emulator("gsm.fkem")
print(emu.parameter_names, emu.bounds)
print(emu.metadata)
prediction = emu.predict(theta)     # array or dictionary of named parameters
table = emu.gsm(theta)              # columns: s, xi_ell in emu.ells order
batch = emu.predict(theta_batch)    # shape (number of points, output_size)
```

The native output vector is **multipole-major**:
`xi_ell0(s[0]), ..., xi_ell0(s[-1]), xi_ell1(s[0]), ...`.
Bounds are inclusive. `predict` rejects nonfinite inputs and extrapolation.
The redshift and all fixed settings are recorded in the model metadata;
they cannot be changed during prediction.

The C client accepts parameters in the model's stored order:

```sh
./fkpt2-emulate gsm.fkem 0.65
```

With no parameter arguments, it reads successive parameter vectors from stdin
and writes one prediction vector per row, keeping the model resident.

## Generate and train a GSM model

The generation configuration declares an ordered parameter box and either a
fixed spectrum or a CLASS cosmology. A fixed spectrum permits varying
`clpt_b1`, `clpt_b2`, `clpt_bs2`, `clpt_b01`, `c1eft`, `c2eft`, and `s2eft`.
These are the [GSM addon's](fkpt2-gsm.md) Lagrangian biases and counterterms.
The spectrum must correspond to the specified `zout`, `Om`, and `h`.

For cosmological training, names prefixed with `class.` vary CLASS inputs and
generate a new linear spectrum at **every** design point. A build with
`CLASSLIBON=1` uses fkPT2's native CLASS addon; other builds need a working
`classy` module. The [CLASS setup guide](class_workflow.rst) describes matching
the native compiler and library settings. For example, save the following as `gsm-design.json`:

```json
{
  "parameters": {
    "class.h": [0.60, 0.80],
    "class.omega_cdm": [0.10, 0.14],
    "class.A_s": [1.6e-9, 2.6e-9],
    "clpt_b1": [0.4, 1.2],
    "clpt_b2": [-0.6, 0.4],
    "s2eft": [0, 10]
  },
  "class": {
    "omega_b": 0.02237,
    "n_s": 0.9649,
    "N_ur": 3.046,
    "P_k_max_h/Mpc": 30
  },
  "fixed": {"zout": 0.5, "model": "LCDM", "numberThreads": 1},
  "s_range": [20, 150],
  "ns": 53,
  "ells": [0, 2, 4]
}
```

The other supported CLASS input names are `omega_b`, `Omega_b`, `Omega_cdm`,
`n_s`, `N_ur`, `N_eff`, `m_ncdm`, `Omega_ncdm`, `omega_ncdm`, and `alpha_s`.
Use a consistent CLASS parametrization; do not supply both physical and
fractional densities for the same component. fkPT2's existing CLASS workflow
synchronizes `Om`, `h`, and the spectrum redshift and validates the background.

```sh
python -m fkpt2_emulator generate gsm-design.json work/gsm-training.npz --samples 60000
python -m fkpt2_emulator train work/gsm-training.npz work/gsm.fkem
```

Generation uses a seeded Latin hypercube, records the configuration, solver binary
hash and spectrum/CLASS backend hash, and checkpoints atomically. Running the same command resumes the saved
design. Failed physical calculations stop generation and preserve completed
targets; they are not replaced by zero vectors. A dataset with incomplete
targets cannot be trained. Resume rejects a changed solver binary, input spectrum,
or design. Keep the solver revision and the generator
configuration with scientific releases.

Defaults are four hidden layers of 128 neurons, the learned gated activation,
and Adam learning rates `1e-2, 1e-3, 1e-4, 1e-5, 1e-6`, doubling the batch size
at each stage. Patience defaults to 100 epochs; use `--patience 1000` for the
longer patience described in the paper. `--activation relu` provides the
3ptWL training activation. These tools use Latin hypercubes rather than the
paper's Korobov design and do not reproduce its original training realization.

The split is approximately 5/6 training, 1/12 validation, 1/12 test. Input
standardization and arcsinh target scales are computed from the training
partition alone. Validation selects weights and controls learning-rate stages.
The independent test partition is used only for the final accuracy report.
The outputs are:

- `gsm.fkem`: portable C inference model, with bounds and provenance.
- `gsm.json`: trained weights and normalization state for re-export.
- `gsm.test.npz`: held-out parameters, direct GSM targets, and predictions.

Choose converged GSM quadratures **before** generating production data. The
targets are point predictions at the stored separations; radial bin averages
and survey windows require the corresponding observation operator.

### Small reproducible demonstration

The included configuration varies only `clpt_b1` at fixed cosmology. It uses
three separations and coarse quadratures to exercise the full workflow.

```sh
python -m fkpt2_emulator generate tests/fixtures/emulator/gsm_demo.json work/gsm-demo.npz --samples 120
python -m fkpt2_emulator train work/gsm-demo.npz work/gsm-demo.fkem \
  --layers 32 32 --epochs 1500 --patience 150 --batch-size 32 \
  --learning-rates 0.01 0.003 0.001
./fkpt2-emulate work/gsm-demo.fkem 0.65
```

This is a software demonstration, not a model validated for observational fits.

### Complete training and MCMC comparison

The runnable [example script](../examples/gsm_emulator_mcmc/run.py) and its
[configuration](../examples/gsm_emulator_mcmc/config.json) generate training
targets, train three networks, and run **both** a direct GSM MCMC fit and an
emulator MCMC fit. The free parameters are `clpt_b1` and `s2eft` at fixed
cosmology and redshift. All three multipoles are fitted at five separations.
The example uses coarse quadratures to keep the direct fit practical.

From the repository root, install Matplotlib alongside the usual Python build
dependencies, then run:

```sh
python3 -m pip install numpy matplotlib Cython setuptools
make example-gsm-emulator
```

This builds the Python extension and runs the complete default example. It
needs neither CLASS nor `emcee`: a small independent-chain random-walk
Metropolis sampler is included. After building, the script also runs from any
working directory when invoked with its absolute path:

```sh
python3 examples/gsm_emulator_mcmc/run.py --output work/gsm_emulator_mcmc
```

The default uses 192 training-design points and four chains of 800 steps per
method, discarding the first 200 steps of each chain. The direct fit performs
a fresh native `fkpt2.compute` call for every in-bounds proposal. Rejections
repeat the previous draw. The current likelihood is cached, but direct GSM
predictions are never replaced by a table, interpolator, or surrogate.

Both methods use the same data, full covariance, uniform box prior, initial
states, random seed, and fixed Gaussian proposal. The shared proposal comes
from the emulator's Jacobian at the prior center; it is fixed before sampling
and does not use the injected truth. The mock covariance has correlated
errors. By default the data equal the direct GSM prediction at the injected
point, allowing a deterministic parameter-recovery check. Add `--add-noise`
to draw a seeded noise realization from that same covariance.

A shorter run is useful for checking a new installation:

```sh
python3 examples/gsm_emulator_mcmc/run.py --quick \
  --output work/gsm_emulator_mcmc_quick
```

This uses 96 design points and 200 steps per chain with 50 discarded. Use
`--steps` and `--burn` to extend a run, or `--config` for an edited configuration.
Short chains can fail the reported mixing checks. Inspect the checks and
increase the chain length when needed. Changing the training design requires
a separate output directory. Repeated runs resume saved training targets;
the report records how many targets were reused and charges only the setup
work performed in that run. Use a fresh output directory to measure the full
cost of generating the training set.

The output directory contains:

| File | Contents |
| --- | --- |
| `training.npz`, `gsm.fkem`, `gsm.json`, `gsm.test.npz` | Training design/targets, portable trained model, weights, independent test predictions |
| `observation.npz`, `initial_states.npz` | Direct mock mean, observations, covariance, truth, and the shared proposal/initial states |
| `direct_chain.npz`, `emulator_chain.npz` | All chain draws, log probabilities, acceptance rates, burn-in, and measured sampling times |
| `parameter_comparison.csv` | Injected values, median and 16th/84th percentiles, split R-hat, ESS, and mean Monte Carlo standard errors |
| `summary.json`, `summary.txt` | Parameter recovery, emulator residuals, diagnostics, timings, speedups, setup amortization, and provenance |
| `likelihood_comparison.npz` | Direct and emulator log likelihoods at identical benchmark points |
| `posterior_comparison.png`, `chains.png` | Posterior overlays and individual chain traces |
| `multipoles.png`, `runtime_comparison.png` | Fitted multipoles and measured runtime comparisons |
| `configuration.json`, `run_source.py` | Effective configuration and the executed example source |

The timing report separates likelihood evaluation and actual MCMC sampling
from data generation, training, model loading, and proposal calibration. It
also reports the speedup for one fit after charging that preparation and an
estimated number of likelihood calls required to amortize it. Benchmark
points are identical for both likelihoods; additional emulator repetitions
cycle those same points. First-call warm-up is excluded from both microbenchmarks.
The default reference fit makes 3,204 likelihood calls, including initial states,
so it can take several minutes even when emulator sampling is almost immediate.

Held-out residuals are whitened with the mock covariance and reported as
`delta_xi.T @ Cinv @ delta_xi`. Summary flags check maximum held-out
`delta_chi2 < 0.1`, median shifts below 0.1 direct-posterior standard deviations,
classical split R-hat below 1.05, and ESS above 100. These are example checks,
not guarantees of convergence or accuracy for observational data.

The included diagnostics use classical, unranked split R-hat and a
multi-chain ESS estimate with the initial monotone sequence of paired
autocorrelations. They do not implement rank-normalized/folded R-hat or
bulk/tail ESS. The definitions follow the
[Stan reference on ESS](https://mc-stan.org/docs/2_31/reference-manual/effective-sample-size.html).
For an observational analysis, use longer chains, more comprehensive diagnostics,
converged GSM quadratures, and the appropriate survey/geometry operators.

### Fit CLASS cosmology, bias and EFT together

The [cosmological configuration](../examples/gsm_emulator_mcmc/cosmology.json)
extends the same script to four free parameters: `class.h`, `class.omega_cdm`,
`clpt_b1`, and `s2eft`. The CLASS baryon density, primordial amplitude and tilt
are fixed in this configuration; edit the `class.` parameter box to fit them
as well. The proposal calculation uses coordinates scaled to the prior box,
including when a parameter such as `class.A_s` is of order `1e-9`.

Every training target and in-bounds direct MCMC proposal generates a new
CLASS spectrum at the requested cosmology and runs GSM with it. The
`compute_gsm_from_class` helper is shared by the training generator and the
direct-fit calculator. With the native addon, spectra remain in memory;
temporary files contain CLASS input settings only. The existing CLASS
workflow synchronizes `Om`, `h`, and redshift with the spectrum. In particular,
the cosmological configuration does **not** fix `Om` or `h` in the GSM options.

Build against a working CLASS archive, following the compiler settings in the
[CLASS setup guide](class_workflow.rst):

```sh
make CLASSLIBON=1 CLASS_DIR=/path/to/class_public example-gsm-emulator-cosmology
```

Alternatively, build the Python extension first and run:

```sh
python3 examples/gsm_emulator_mcmc/run.py --cosmology \
  --output work/gsm_emulator_mcmc_cosmology
```

If an isolated extension was built in another directory, use `--module-dir`.
For example, the native CLASS extension used in the local verification run is:

```sh
python3 examples/gsm_emulator_mcmc/run.py --cosmology \
  --module-dir build/emulator-class-module \
  --output work/gsm_emulator_mcmc_cosmology
```

A build without the native CLASS addon falls back to a working `classy`
installation. The selected backend and actual extension path are recorded.
Neither backend replaces CLASS with a spectrum rescaling or a precomputed grid.
The configuration also records the CLASS primordial spectrum, density
parametrization and Fourier cutoff used in the calculation.

Defaults are 384 design points, separate networks with two hidden layers of
64 neurons for each of `xi0`, `xi2`, and `xi4`, and seven separations between
35 and 115 Mpc/h. Both reference and emulator fits use four independent
chains of 1,200 steps, discarding the first 300, and four worker processes.
Set `--workers 1` for serial sampling or `--workers 2` for two processes.
Both methods always use the same worker count and the same proposals.

Each worker creates its own native workspace and loads the model once.
The multiprocessing backend uses `spawn`; native model handles are not
pickled and solver workspaces are never shared across processes. The
`class_threads` setting limits CLASS's internal threads through
`OMP_NUM_THREADS`; together with the worker count it determines CPU use.
The default cosmological example uses four CLASS threads per worker.

Sampling times include worker startup and shutdown. Likelihood microbenchmarks
run serially and include the complete CLASS + GSM call for the direct method.
The report separately gives speedup at the configured MCMC parallelism, speedup
after charging data generation and training, and setup amortization. It records
the actual number of direct CLASS evaluations during sampling. Training targets
remain checkpointed, and a changed solver binary or spectrum design requires
a different output directory.

The output files and recovery checks are the same as in the fixed-spectrum
example. Cosmological posteriors and trace figures expand to include every
parameter. `--add-noise`, `--quick`, `--steps`, and `--burn` also work in this
mode. The quick mode is an installation check, not an accuracy or convergence
claim.

These are synthetic data at fixed model coordinates and a fixed redshift.
The `--cosmology` profile tests joint cosmological/nuisance recovery and
acceleration without geometry or survey operators. The `--survey` profile
below adds them. An observational analysis still needs the actual survey
response, converged perturbation-theory quadratures and suitable diagnostics.

### AP, survey-window and radial-bin corrections

Run the [survey configuration](../examples/gsm_emulator_mcmc/survey.json) with
the same native CLASS build:

```sh
python3 examples/gsm_emulator_mcmc/run.py --survey \
  --module-dir build/emulator-class-module \
  --output work/gsm_emulator_mcmc_survey
```

For another native build or a working `classy` installation, omit or change
`--module-dir` as appropriate. A build-and-run target is also available:

```sh
make CLASSLIBON=1 CLASS_DIR=/path/to/class_public example-gsm-emulator-survey
```

This profile fits the same four parameters. It trains raw `xi0`, `xi2`, and
`xi4` on 177 separations from 25 to 135 Mpc/h, using 512 design points and
96-by-96 hidden layers. The raw spacing is 0.625 Mpc/h. Eight observed bins
cover 35 to 115 Mpc/h in a specified **fiducial** cosmology. The prior-box
corners are checked for AP coverage before generating training data; remapping
outside the raw grid raises an error.

The neural network predicts true, unwindowed multipoles. The reusable
[observation module](../python/fkpt2_observation.py) applies identical operations
to direct GSM and emulator predictions, including when constructing the mock.
Its fast distance calculation solves the flat LambdaCDM Friedmann equation
with photons, ultra-relativistic species and optionally one standard thermal
massive neutrino species. The latter uses 64-point Gauss-Laguerre Fermi-Dirac
energy integrals, including the transition between relativistic and massive
behavior; it is not replaced by pressureless matter. Specify `N_ncdm=1` and
exactly one of `m_ncdm`, `omega_ncdm` or `Omega_ncdm`. The default thermal
temperature is CLASS's `T_ncdm=0.71611`. Multiple massive species, nonthermal
distributions, chemical potentials, nonunit degeneracy, curvature and extra
background sectors are rejected. CLASS constants and an independent CLASS
background probe validate both massless and massive cases. The emulator
likelihood does not run CLASS to obtain AP distances.

For physical distances, the AP factors are `H_fid/H_model` and
`D_M_model/D_M_fid`. Here the raw model is in Mpc/h_model and observed bins
are in Mpc/h_fid. The implemented factors therefore include the unit conversion:

```text
q_parallel = (h_model/h_fid) H_fid(z)/H_model(z)
q_perp     = (h_model/h_fid) D_M_model(z)/D_M_fid(z)
s_true     = s_fid sqrt(q_parallel^2 mu_fid^2 + q_perp^2 (1-mu_fid^2))
mu_true    = q_parallel mu_fid / (s_true/s_fid)
```

These are geometric remappings, without a sound-horizon rescaling or a
Fourier-space volume prefactor. A dimensionless configuration-space
correlation is evaluated at the remapped coordinates. The example deliberately
uses a fiducial cosmology different from the injected one, so AP is nontrivial.

AP and the angular window are applied in a **joint** quadrature. At each
fiducial radius and angle, the code reconstructs the true correlation from the
supplied raw multipoles, evaluates it at `(s_true, mu_true)`, multiplies by the
pair window `Q(s_fid, mu_fid)`, and only then projects the observed multipoles.
It does not truncate the AP-mapped angular dependence back to `ell=0,2,4`
before applying the window. The intrinsic true GSM model still uses the
available `ell=0,2,4` approximation.

The angular-window multiplication follows the masked-correlation approach
of [Wilson et al.](https://arxiv.org/abs/1511.07799). Eight radial Gauss-Legendre
nodes would be insufficient for some of the resolved structure; the default
uses 16 radial and 96 angular nodes. Bin averages use `s_fid^2 ds_fid` weights.
The run tests doubled angular/radial orders and doubled raw-grid resolution
at the injected point, reporting differences under the observed covariance.

#### The synthetic window and estimator convention

No measured survey-window file is bundled. The default is the analytic
autocorrelation of a Gaussian selection function with transverse radius
160 Mpc/h_fid and parallel radius 100 Mpc/h_fid:

```text
selection(x) = exp[-x_perp^2/(2 R_perp^2) - x_parallel^2/(2 R_parallel^2)]
Q(s,mu)      = exp[-s^2 ((1-mu^2)/R_perp^2 + mu^2/R_parallel^2)/4]
```

Thus this is a physically specified, positive random-pair window rather than
an arbitrary perturbation of the multipoles. It is a synthetic closure test,
not a mask for BOSS, DESI or another observed survey.

Window normalization must match the data estimator. The default
`normalization="pair_monopole"` models a random-pair-weighted multipole
estimator normalized by the random-pair monopole in each radial bin:

```text
observed_xi_ell(bin) =
  [(2ell+1)/2] integral_bin ds s^2 integral_-1^1 dmu
      Q(s,mu) xi_true(s_true,mu_true) L_ell(mu)
  / integral_bin ds s^2 Q0(s)

Q0(s) = (1/2) integral_-1^1 dmu Q(s,mu)
```

With `normalization="global"`, the denominator is instead `integral ds s^2`:
this gives the globally normalized masked-field pseudo-multipoles, retaining
the radial `Q0` attenuation. These conventions are different. A correlation
estimator already corrected by random pairs in every angular cell must not
be given an additional pair-weighting correction unless its calibrated
response requires one. The operator never silently renormalizes imported
window multipoles at each radius.

#### Import a measured window

Two NPZ formats are supported. File paths in a configuration are resolved
relative to that configuration file and their SHA-256 hashes are recorded.
All separations and selection radii use fiducial Mpc/h.

For normalized random-pair multipoles, set:

```json
"window": {
  "kind": "rr_multipoles",
  "path": "survey_rr.npz",
  "normalization": "pair_monopole"
}
```

The file contains `s` (increasing radius), `ells` (starting with zero), and
`Q` with shape `(len(s), len(ells))`. Its convention is
`Q(s,mu) = sum Q_L(s) L_L(mu)`, with even `L` up to 16. `Q0` must be positive,
the reconstructed window must be nonnegative, and the radial coverage must
include all observed bin edges. Choose the normalization appropriate to the
estimator; retain the measured radial `Q0` when it contributes to bin weights.

For an externally calibrated mixing matrix, set:

```json
"window": {"kind": "matrix", "path": "survey_matrix.npz"}
```

This file contains a finite square `matrix`, plus `s` and `ells` matching the
observed bin centers and multipole order. The matrix acts on the AP-remapped,
volume-binned vector in multipole-major order. It can mix multipoles and
radial bins and can encode an integral-constraint correction calibrated on
that same input basis. Negative matrix entries are allowed. Do not combine
it with another copy of the same window correction.

The default Gaussian example assumes the ensemble mean density is known;
it does not estimate an integral constraint from the mock. A real mask,
integral constraint, wide-angle terms and estimator normalization must be
provided consistently for an observational fit. The matrix interface here
requires the same square input/output bin basis; a survey response requiring
additional scales needs that input basis extended explicitly.

#### Outputs and validation

Alongside the chains, recovery table and runtime figures, the run writes:

- `observation_operator.npz`: raw/observed grids, quadrature nodes, pair window,
  projection kernel and the full linear observation matrix **at the truth**.
  That matrix is an audit artifact; the likelihood recomputes AP at each point.
- `observation_stages.npz` and `observation_corrections.png`: uncorrected,
  AP-only and AP-plus-window predictions at the injected cosmology.
- `operator_checks` in `summary.json`: AP factors, the effect of omitting
  each correction, quadrature/grid convergence and matrix agreement.

The likelihood covariance is defined in the observed, corrected data space;
it is not convolved a second time. Held-out emulator residuals are transformed
with each test point's own AP factors and window before being compared with
that covariance. Proposal calibration and both runtime benchmarks include
the complete observation operator. The report charges operator setup and
validation to preparation, and uses identical worker counts for both MCMC fits.

```sh
make test-observation-operator
python3 tests/test_observation_operator.py --class-dir build/emulator-class-source
```

The optional second command compiles an independent CLASS background probe;
use matching compiler/runtime options for a different CLASS build. The tests
also check exact bin averages, h-unit cancellation at fixed density fractions,
analytic multipole-mixing coefficients, joint AP/window projection, imported
matrices and domain/background rejection. The interpolation and observation
operator checks do not replace convergence testing of the underlying GSM
quadratures or validation of an actual survey response.

#### Measured AP/window example

The full `survey.json` run used native CLASS, four workers for each method,
1,200 steps per chain and 300 discarded steps, fitting a noiseless mean mock.
The window is the synthetic Gaussian selection described above. The recovered
medians and central 68% intervals were:

| Parameter | Injected | Direct CLASS + GSM | C emulator |
| --- | ---: | ---: | ---: |
| `h` | 0.67 | 0.670122 [0.668513, 0.671747] | 0.670154 [0.668368, 0.671871] |
| `omega_cdm` | 0.12 | 0.120079 [0.119458, 0.120685] | 0.120028 [0.119455, 0.120690] |
| `clpt_b1` | 0.65 | 0.650669 [0.643425, 0.657792] | 0.650571 [0.643674, 0.657852] |
| `s2eft` | 4 | 3.95850 [3.42172, 4.48997] | 3.98996 [3.44005, 4.50812] |

Every injected value lies inside both intervals. The largest median difference
is 0.083 direct-posterior standard deviations; split R-hat is at most 1.035,
and ESS is at least 184 across both fits. These are the example's classical,
unranked split R-hat and initial-monotone-sequence ESS diagnostics.

| Timing | Direct CLASS + GSM | Emulator |
| --- | ---: | ---: |
| Median complete likelihood, serial | 290.0 ms | 0.352 ms |
| Four-chain MCMC, including worker startup | 395.72 s | 0.90 s |
| MCMC plus emulator preparation | 395.72 s | 176.59 s |

No cached training targets were used. Generating all 512 targets took 150.92 s,
training took 24.43 s, and total preparation including loading, proposal
calibration and observation-operator checks took 175.69 s. The speedups were
824x per complete likelihood, 440x during MCMC and **2.24x for one fit including
preparation**. The direct sampler performed 4,799 fresh CLASS/GSM calculations
in 4,804 likelihood calls; the remaining calls were rejected by the box prior.
The emulator sampler performed no CLASS calculations. Timing depends on the
machine, threading and numerical settings.

After transforming the 42 held-out residuals through AP and the window, the
maximum squared covariance-weighted residual was 0.00611. At the injected
point, doubling the observation quadrature gave delta chi-squared 0.000334,
and doubling raw radial-grid resolution gave 0.000782. The AP factors were
`q_parallel=0.983338` and `q_perp=0.991622`; omitting AP while retaining the
window changed the prediction by delta chi-squared 384.5. Omitting the window
while retaining AP gave 2447.8. These are prediction differences at fixed
injected parameters, not refits with incorrect operators.

The full chains, configuration, source snapshot, binary hashes, detailed
statistics and figures are in `work/gsm_emulator_mcmc_survey/`. A rerun into
that directory reuses targets and reports the reduced preparation time; use a
new output directory for another cold-start benchmark.

### Measured survey data and BOSS input status

The runner now accepts a `survey_data` configuration. It reads measured
multipoles and their full covariance, rather than generating a mock. Both
methods use the same data, covariance policy, additional priors and observation
operator, including in spawned workers. Tables and plots report constraints
without drawing injected parameter values. The saved `truth` is `null`.

The official Satpathy SDSS full-shape archive has been downloaded and audited
in `work/boss_dr12/input/`. Each
redshift bin has 202-point monopole/quadrupole files and a 48-by-48 covariance.
The files do not supply covariance bin labels or rebinning weights. They are
not the matched 20--130 Mpc/h inputs and 1,000-mock covariance used in the
[GSM paper](https://arxiv.org/abs/2310.17834). The public measurement analysis
uses 997 mocks. Treating the matrix as a covariance for an arbitrary subset
or average of the finely sampled data would invent a data basis.

The public author repositories inspected do not bundle that matched BOSS
input set. Inspection of the original measurement paper and public
[CLPT_GSRSD theory code](https://github.com/wll745881210/CLPT_GSRSD) did not
establish the covariance-to-measurement bin map. That unresolved archive is
recorded in `input_audit.json`, with URLs, filenames, shapes and hashes.
Recreate its download/audit with:

```sh
python3 examples/gsm_emulator_mcmc/fetch_boss.py
```

The [official release index](https://www.sdss3.org/science/boss_publications.php)
links the archived measurements. Post-reconstruction BAO data and Fourier-space
window functions are different observables; they are not substitutes for the
requested pre-reconstruction GSM fitting inputs.

#### Documented CMASS data and runnable comparison

The real-data example instead uses the explicitly labelled **CMASS NGC,
z=0.57** container distributed with
[PyBird](https://github.com/pierrexyz/pybird). Its provenance identifies
[the FCFC BOSS correlation-function analysis](https://arxiv.org/abs/2110.07539).
This is the alternative CMASS sample selected for this comparison, rather than
the GSM paper's z1/z3 samples. Only pre-reconstruction correlation multipoles
are fitted; post-reconstruction BAO and other sky regions are excluded.

`prepare_cmass.py` pins commit `e1337ef70cf6df66adb2c570c065595563aa9574`,
Git blob `4b61d531681d35fb6fffbf38da737e854ee3c6ce`, file size 16,050,656 bytes,
and SHA-256 `a58e345623aaee3167d9fa6cc657cc3d2c891e4172188f606ffbce388a45e72a`.
The [original likelihood reader](https://github.com/pierrexyz/pybird/blob/e1337ef70cf6df66adb2c570c065595563aa9574/pybird/io_pb.py#L179-L215)
defines the mapping explicitly:

| Quantity | Source / selection |
| --- | --- |
| Radial axis | `cmass_ngc/bCf/x`, 39 centers from 7.5 to 197.5 Mpc/h |
| Multipoles | `bCf/l0`, `bCf/l2`, `bCf/l4`, in multipole-major order |
| Full covariance | `bCf/cov`, 117 by 117 |
| Chosen data | xi0 and xi2, centers 32.5 through 127.5; 30--130 Mpc/h edges |
| Selected covariance indices | 5--24 followed by 44--63, zero-based, on **both axes** |
| Mock count | `bCf/nsims = 2048`; 40-dimensional Hartlap precision factor 2006/2047 |
| Fiducial geometry | Stored `fid/H = 1.3718053425836065` and `fid/D = 0.3133754466547983` |

The geometry fields are H/H0 and H0*DA/c. They are used verbatim, with
`h_fid=0.676` solely as a unit convention that cancels from the AP ratios.
The approximate `fid/Omega_m=0.31` label does not replace the stored distances.
The release's configuration-space likelihood disables the Fourier-space survey
mask. Its angular-cell Landy-Szalay estimator already divides by RR: this
example accordingly uses an identity residual window, rather than applying
the release's power-spectrum mask to configuration-space data.

Install NumPy, Matplotlib, h5py and SciPy, then use the native CLASS/emulator
build described above. From the project root:

```sh
python3 examples/gsm_emulator_mcmc/prepare_cmass.py --download
python3 examples/gsm_emulator_mcmc/run.py \
  --config examples/gsm_emulator_mcmc/cmass_ngc.json --check-inputs
OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 \
python3 examples/gsm_emulator_mcmc/run.py \
  --config examples/gsm_emulator_mcmc/cmass_ngc.json \
  --module-dir build/emulator-class-module \
  --output work/boss_dr12/cmass_ngc_final
OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 \
python3 examples/gsm_emulator_mcmc/validate_cmass.py \
  --module-dir build/emulator-class-module \
  --comparison work/boss_dr12/cmass_ngc_final
```

The checked-in configuration contains a measured direct-GSM pilot for this
data/model. To recompute it and make a fresh training profile, run:

```sh
OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 \
python3 examples/gsm_emulator_mcmc/pilot_cmass.py \
  --module-dir build/emulator-class-module \
  --write-config work/boss_dr12/cmass_fresh_profile.json
```

Pass that generated JSON to `run.py --config`. The pilot's measured runtime is
charged to preparation. A resumed output directory reuses training targets;
use a new directory to measure a cold start. Download and additional validation
times are separate from the fit benchmark.

Seven parameters vary: h, omega_b, omega_cdm, A_s, Lagrangian b1, Lagrangian b2
and sigma-squared EFT. Both methods retain the same broad priors, a Gaussian BBN
prior and uniform ln(A_s). The supported nonlinear model is massless-neutrino
LCDM with fixed n_s=0.97 and vanishing tidal/derivative biases. The dispersion
counterterm is restricted to [0,100] (Mpc/h)^2 because negative values encountered
the native Gaussian velocity-variance guard. These restrictions differ from
the original GSM paper; the result is a comparison for the stated model.

The 1,024-point training design is a bounded Gaussian around the local pilot,
with A_s sampled in logarithmic coordinates. The C network predicts the
**observed** 40-element AP-remapped, bin-averaged vector; AP is embedded during
training and is not applied again at inference. A fixed ellipsoidal trust
region invokes direct CLASS/GSM outside radius 4.5. This preserves the original
prior support rather than truncating it to the training cloud. Solver fallback
counts and its full wall time are included in the emulator MCMC benchmark.
The example's `HybridModel` performs this switch; standalone C consumers must
apply the same trust-region check recorded in `configuration.json`.
The fixed observation operator is part of this model's metadata; changing the
redshift, fiducial geometry, bins or estimator requires retraining.

The final MCMC configuration uses four independently scheduled chains, each
with 3,200 steps and 600 discarded draws. The internal proposal coordinates
include ln(A_s) and ln(1+b1). Their exact density Jacobian is included; saved
chains and log densities are converted back to physical parameter coordinates.
A surrogate-only calibration run chooses one fixed covariance before sampling;
both methods then use that covariance, the same initial states and per-chain
random seeds. Calibration draws are stored separately and never used as reported
posterior samples. Calibration time is charged to preparation. Independent
scheduling lets chains advance without waiting at every proposal for the slowest
worker.

Optional independent diagnostics use ArviZ 0.22.0:

```sh
python3 -m pip install arviz==0.22.0
python3 examples/gsm_emulator_mcmc/diagnose_chains.py \
  --comparison work/boss_dr12/cmass_ngc_final
```

This writes `convergence_arviz.json` with rank-normalized/folded R-hat,
bulk/tail ESS, and Monte Carlo errors for means, medians and interval endpoints.
The local verification installed ArviZ under `work/boss_dr12/analysis-deps`;
prefix the diagnostic command with `PYTHONPATH=work/boss_dr12/analysis-deps`
to use that isolated copy. These postprocessing times are separate from the
MCMC benchmark. The quantile Monte Carlo errors help distinguish sampler
variation from a shift caused by surrogate error.

#### Completed CMASS comparison

The cold run in `work/boss_dr12/cmass_ngc_final/` fits the actual CMASS NGC
measurements. Each method retained 2,600 draws from each of four chains.
The following are posterior medians and equal-tailed 68% intervals, conditional
on the massless-neutrino, fixed-tilt, positive-dispersion model specified above.
The bias parameters are Lagrangian; the dispersion parameter is in (Mpc/h)^2.
Real data supply no injected parameter truth.

| Parameter | Direct CLASS + GSM | C emulator with direct fallback |
| --- | --- | --- |
| h | 0.7010 [0.6836, 0.7182] | 0.7016 [0.6859, 0.7168] |
| omega_b | 0.022367 [0.022002, 0.022735] | 0.022362 [0.021986, 0.022728] |
| omega_cdm | 0.12342 [0.11417, 0.13360] | 0.12328 [0.11285, 0.13362] |
| 10^9 A_s | 1.503 [1.227, 1.846] | 1.448 [1.195, 1.824] |
| b1 | 1.405 [1.144, 1.683] | 1.447 [1.160, 1.720] |
| b2 | 1.864 [-0.794, 5.692] | 2.335 [-0.604, 6.321] |
| sigma-squared EFT | 42.19 [10.69, 77.81] | 42.69 [15.25, 78.55] |

The maximum median shift is 0.171 of the direct posterior standard deviation
(A_s). The emulator/direct interval-width ratios span 0.894--1.069. Consequently
the optional check requiring **every median shift below 0.1 sigma fails** for
A_s, b1 and b2. Mean differences are at most 1.48 of the reported combined mean
Monte Carlo error scale. ArviZ's median-error comparison reaches 2.08 for A_s;
common random numbers make these quadrature error sums descriptive rather than
an independent-sample hypothesis test. These finite chains do not establish
sub-0.1-sigma agreement of every marginal median.

Independent ArviZ diagnostics are:

| Method | Maximum rank R-hat | Minimum bulk ESS | Minimum tail ESS |
| --- | --- | --- | --- |
| Direct | 1.0261 | 232 | 234 |
| Emulator/fallback | 1.0306 | 145 | 245 |

The example's classical split-R-hat <1.05 and ESS >100 checks pass for every
parameter in both methods. These are workflow thresholds, not a claim of 1%
Monte Carlo precision. Acceptance rates were 19.9--21.3% for direct GSM and
19.9--21.8% for the emulator/fallback sampler.

Measured wall times, with four worker processes for each sampler:

| Cost | Seconds |
| --- | --- |
| Direct pilot, charged to preparation | 55.02 |
| 1,024 fresh CLASS/GSM targets and observed-vector conversion | 204.24 |
| Neural training | 48.82 |
| Total preparation, including calibration/operator checks | 309.90 |
| Direct MCMC | 1820.63 |
| Emulator/fallback MCMC | 617.07 |
| One emulator fit including preparation | 926.98 |

The measured sampling speedup is **2.95x**, and the one-fit speedup including
preparation is **1.96x**. The direct sampler made 9,227 fresh CLASS/GSM calls;
the emulator sampler made 2,860 fallback calls. Both made 12,804 likelihood
calls. The speedup includes prior rejections, fallback, and worker startup and
shutdown. The direct reference uses the same surrogate-calibrated proposal;
its quoted sampling cost excludes the shared calibration, which is charged to
the emulator's preparation.

The serial posterior-point likelihood median was 0.7425 s for direct GSM and
36.42 microseconds for the emulator/fallback callable, a 20,389x ratio. Twelve
direct posterior points were paired, with the emulator timing cycling them
200 times. The emulator callable's **total** timed cost was 13.02 s because
some points invoked native fallback. The median microbenchmark ratio therefore
does not describe the full MCMC acceleration; use the measured 2.95x above.
No training targets were reused in this cold benchmark. Build/download time,
development attempts and additional postprocessing are outside these fit costs.

Validation uses the full covariance, not just its diagonal. Across 85 held-out
targets, the maximum squared covariance distance was 0.005455. Among 32 direct
posterior draws, the maximum was 0.001910 and the maximum absolute log-likelihood
difference was 0.04074; four of those points used exact fallback. Doubling the
CLPT/streaming integration settings changed the direct prediction by squared
covariance distance 0.000112 at the pilot and 0.000117 at the direct posterior
median. Extending the streaming support and real-space table gave distances
below 0.000044. AP quadrature and raw-grid refinement checks also passed the
0.01 limit. These checks test numerical/emulator accuracy for this stated GSM
model; they do not assess missing theory or observational systematics.

The directory contains `summary.json`, `parameter_comparison.csv`, both chains,
the trained C model, raw/observed training sets, the exact `survey_input.npz`,
`convergence_arviz.json`, `additional_validation.json`, source/configuration
snapshots, and figures for constraints, traces, multipoles, corrections and
runtime. The detailed validation JSON records the sampled points and hashes.
All 39 targeted tests pass: nine C-emulator, nine sampler, thirteen measured-data,
and eight observation/independent-CLASS geometry tests. Separate small native
fixtures exercised parallel generation, independent scheduling, transformed
sampling and direct-call accounting; their short-chain outputs are not BOSS
constraints.

#### Longer chains and sampling-noise analysis

The completed follow-up supports finite-chain variation as the main cause of
the original 0.171-sigma discrepancy. The largest long-run median difference
is 0.050 sigma; the paired estimate of the largest emulator-induced median
change is 0.0053 sigma. The updated constraints and measured costs follow below.

The follow-up uses eight fresh, independent chains per method, 12,800 steps
per chain and 2,000 discarded draws. This gives 86,400 retained draws per
method. The model, data, priors, trained weights, observation operator and
calibrated proposal remain fixed. Four original pilot starting points are
retained and four more are generated by small, bounded perturbations of those
points. Both methods use the same starting points. Their random streams are
independent across methods and chains, using
[NumPy SeedSequence namespaces](https://numpy.org/doc/1.26/reference/random/parallel.html).
This removes the common-random-number complication in comparing Monte Carlo
errors. The eight-process runs execute sequentially with equal parallelism.

```sh
OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 \
python3 examples/gsm_emulator_mcmc/sample_saved.py \
  --baseline work/boss_dr12/cmass_ngc_final \
  --output work/boss_dr12/cmass_ngc_long \
  --chains 8 --workers 8 --steps 12800 --burn 2000 --checkpoint-steps 1000
PYTHONPATH=work/boss_dr12/analysis-deps \
python3 examples/gsm_emulator_mcmc/diagnose_chains.py \
  --comparison work/boss_dr12/cmass_ngc_long
OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 \
python3 examples/gsm_emulator_mcmc/sampling_noise.py \
  --comparison work/boss_dr12/cmass_ngc_long \
  --output work/boss_dr12/cmass_sampling_study/long --replicates 512
```

Repeat the sampling command to resume an interrupted run. Each chain saves
its physical draws, transformed state, cached log density, exact generator
state and evaluation counters every 1,000 steps. A tested split run reproduces
the uninterrupted trajectory exactly. The runner verifies the baseline data,
trained model, native solver and likelihood-source hashes before sampling.
It reuses training and the proposal without adaptation. Its runtime report
separates current sampling from the original measured cold preparation charged
once. Comparing the short and long wall times also requires accounting for the
change from four to eight worker processes.

`sampling_noise.py` evaluates the emulator/direct log-density ratio at saved
direct posterior draws. The priors are identical; outside the trust region,
the emulator path uses direct GSM and the ratio is exactly one. Four direct
and four emulator stored log densities are checked against fresh calculations.
Self-normalized importance weights estimate the posterior change caused by
the emulator using the **same direct draws**, following the importance-sampling
identity in [Vehtari et al.](https://www.jmlr.org/papers/volume25/19-556/19-556.pdf).
This paired calculation has much less Monte Carlo noise than subtracting two
independently estimated marginal medians.

Uncertainty is assessed with circular-block bootstrap resampling, using blocks
of 256, 512 and 1,024 draws; 512 is the primary length and the others assess
sensitivity. Blocks preserve temporal and parameter correlations. The original
shared-stream chains use aligned resampling; the new independent-stream chains
use independent resampling across methods. The method is a circular block
resampler, as described in the
[Politis and Romano publication list](https://mathweb.ucsd.edu/~politis/DPpublication.html),
not an independent-draw bootstrap. The reported weight-concentration fraction
measures importance-weight stability and is **not** a MCMC effective sample size.
Rank R-hat, bulk/tail ESS and quantile Monte Carlo errors are checked separately.

Run the same analysis on `cmass_ngc_final`, with output under
`cmass_sampling_study/short`, to reproduce the original-chain check. The saved
JSON includes observed median shifts, paired reweighting shifts, block-length
sensitivity and estimated simultaneous bootstrap intervals for the remaining
median differences. Quantiles for this diagnostic use the inverse empirical
CDF; the parameter tables retain NumPy's interpolated quantiles. Finite chains
and a finite reweighting sample cannot prove exact posterior equality.

The completed long run is in `work/boss_dr12/cmass_ngc_long/`. Its posterior
medians and equal-tailed 68% intervals are:

| Parameter | Direct CLASS + GSM | C emulator with direct fallback |
| --- | --- | --- |
| h | 0.70241 [0.68630, 0.71917] | 0.70238 [0.68631, 0.71925] |
| omega_b | 0.022377 [0.022012, 0.022738] | 0.022359 [0.022009, 0.022727] |
| omega_cdm | 0.12389 [0.11421, 0.13480] | 0.12383 [0.11378, 0.13493] |
| 10^9 A_s | 1.461 [1.189, 1.824] | 1.471 [1.202, 1.828] |
| b1 | 1.438 [1.155, 1.724] | 1.433 [1.157, 1.714] |
| b2 | 2.394 [-0.559, 6.368] | 2.400 [-0.494, 6.156] |
| sigma-squared EFT | 42.68 [12.69, 78.69] | 43.74 [13.52, 79.14] |

These remain conditional on the stated CMASS NGC likelihood, priors,
massless-neutrino cosmology, fixed n_s and positive EFT dispersion. They are
constraints from measured data, with no injected truth. The interval-width
ratios now span 0.960--1.027. Every median passes the example's optional
0.1-sigma agreement check.

Signed shifts below mean emulator minus direct, in units of the direct
posterior standard deviation **of that run**. The last column is the long-run
Monte Carlo standard error of the difference between independently sampled
medians, using the primary 512-draw circular blocks. The paired column estimates
the likelihood-induced change using one set of direct draws; it has much
smaller uncertainty.

| Parameter | Original median difference | Long median difference | Paired target median change | Long difference MCSE |
| --- | --- | --- | --- | --- |
| h | +0.0356 | -0.0016 | -0.0002 | 0.0275 |
| omega_b | -0.0142 | -0.0503 | -0.0001 | 0.0311 |
| omega_cdm | -0.0150 | -0.0052 | -0.0053 | 0.0309 |
| A_s | -0.1707 | +0.0312 | +0.0015 | 0.0303 |
| b1 | +0.1620 | -0.0190 | -0.0018 | 0.0328 |
| b2 | +0.1501 | +0.0019 | +0.0005 | 0.0357 |
| sigma-squared EFT | +0.0178 | +0.0378 | +0.0011 | 0.0415 |

The largest independent median difference is 1.67 combined ArviZ median
Monte Carlo errors (omega_b); A_s is 1.10. The estimated simultaneous 95%
block-bootstrap intervals for all seven residual differences, after subtracting
the paired emulator effect, include zero for each block length 256, 512 and
1,024. For A_s the paired median correction is +0.00150 sigma, with a 95%
percentile interval [0.00027, 0.00377]. The largest paired correction is for
omega_cdm: -0.00531 sigma, interval [-0.00831, -0.00228]. Its paired mean
correction is -0.00419 +/- 0.00022 sigma (one bootstrap standard error).
Thus a small emulator effect remains measurable, while the original
0.17-sigma difference is much larger than that effect and does not persist
in the longer independent fits.

| Method | Maximum rank R-hat | Minimum bulk ESS | Minimum tail ESS |
| --- | --- | --- | --- |
| Direct | 1.00640 | 1,770 | 2,475 |
| Emulator/fallback | 1.00652 | 1,824 | 2,353 |

All 86,400 saved direct posterior draws enter the reweighting calculation.
At 17,585 of these points the hybrid likelihood uses exact fallback, hence
unit density ratio. Four fresh direct and four fresh hybrid evaluations
reproduce their saved log densities exactly. The raw weight-concentration
fraction is 0.999715; the maximum absolute log-density ratio over these draws
is 0.22055. This concentration statistic is separate from the MCMC ESS above.

Measured sampling costs, with **eight worker processes for each method**:

| Cost | Active-system elapsed seconds | Minutes |
| --- | --- | --- |
| Direct MCMC | 10,348.34 | 172.47 |
| Emulator/fallback MCMC | 3,529.60 | 58.83 |
| Original cold preparation plus current saved-model setup | 309.92 | 5.17 |
| One emulator fit including that preparation | 3,839.51 | 63.99 |

The sampling speedup is **2.93x**; charging the original measured preparation
once gives **2.70x**. This follow-up reuses the trained model, so current target
generation and training costs are zero. Each sampler made 102,408 likelihood
calls. Direct GSM needed 73,793 fresh CLASS/GSM calculations; the hybrid needed
23,419 fallback calculations. Acceptance rates were 19.7--21.1% and
20.4--21.8%, respectively. The original four-process benchmark remains above;
the short and long raw times involve different parallelism and workloads.

The timer on this Mac excludes whole-system suspend and includes ordinary
scheduling and waits. Recorded calendar elapsed times were about 14,912.08 s
for direct and 3,529.68 s for the hybrid. The direct run crossed a confirmed
clamshell-sleep interval; its calendar time exceeds active-system elapsed by
4,563.74 s (76.06 minutes). `execution_observation.json`,
`wall_timing_observations.json` and `sampling_times.json` preserve this timing
audit. The speedups above use active-system elapsed for both methods.

The updated serial likelihood medians are 0.7756 s and 37.37 microseconds,
while the hybrid's total 200-call microbenchmark costs 12.19 s because of
fallback. Use the measured 2.93x MCMC acceleration when budgeting a fit.

Fresh checks at 32 long-run posterior draws give maximum squared covariance
distance 0.001327 and maximum absolute log-likelihood difference 0.08507;
six points use exact fallback. Combined numerical refinement changes the
direct prediction by squared covariance distance 0.000112 at the pilot and
0.000124 at the new direct posterior median. Extended streaming support
gives distances at most 0.000072. These checks concern the stated model's
numerical accuracy and emulator approximation.

The long directory contains the updated CSV, chains, predictions, diagnostics,
figures, exact input bundle, trained weights and source/hash snapshots.
`work/boss_dr12/cmass_sampling_study/` contains both reweighting analyses and
`sampling_noise_comparison.png`. To regenerate the remaining analysis products:

```sh
OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 \
python3 examples/gsm_emulator_mcmc/sampling_noise.py \
  --comparison work/boss_dr12/cmass_ngc_final \
  --output work/boss_dr12/cmass_sampling_study/short --replicates 512
OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 \
python3 examples/gsm_emulator_mcmc/validate_cmass.py \
  --module-dir build/emulator-class-module \
  --comparison work/boss_dr12/cmass_ngc_long \
  --output work/boss_dr12/cmass_ngc_long/additional_validation.json
python3 examples/gsm_emulator_mcmc/plot_noise.py \
  --short work/boss_dr12/cmass_sampling_study/short/sampling_noise.json \
  --long work/boss_dr12/cmass_sampling_study/long/sampling_noise.json \
  --output work/boss_dr12/cmass_sampling_study/sampling_noise_comparison.png
```

All 44 current targeted tests pass: nine C-emulator, ten sampler, four
checkpoint/reweighting, thirteen measured-data and eight observation/CLASS
geometry tests. The checkpoint tests verify exact interrupted-run continuation;
the noise-analysis tests include a known Gaussian shift, identical likelihoods
and an autocorrelated-chain bootstrap check.

#### Further optimization from Cosmoprimo and Capse

The local Cosmoprimo and Capse checkouts were inspected after the long CMASS
comparison. Capse's pretrained networks predict CMB angular spectra, as its
[documentation](https://cosmologicalemulators.github.io/Capse.jl/stable/) describes.
They supply no GSM or linear matter-spectrum weights. The inspected Cosmoprimo
`emulators/ace.py` uses separate `jaxmapse` components for linear matter spectra
and `jaxcapse` for CMB spectra. A matter-spectrum emulator could replace the
CLASS spectrum-generation component after matching units, growth conventions,
parameter support and accuracy; CLPT and streaming would still need evaluation.

For the current CMASS hybrid, the main opportunity is better coverage. The
neural likelihood median is already 37.37 microseconds, whereas 23,419 of
102,408 likelihood calls (22.87%) required direct fallback. A read-only audit
of all 86,400 retained direct draws found that 17,585 (20.35%) lie outside the
radius-4.5 trust ellipsoid; none lie outside the raw network's parameter box.
Evaluating the **raw** network there against the saved direct log densities
gave median absolute log-density error 0.1199, 95th percentile 1.5059 and
maximum 12.2898. The production hybrid uses exact fallback at those points.
These errors identify regions needing more training and validation before the
trust region can grow. The audit is saved separately in
`work/boss_dr12/optimization_audit/coverage_audit.json`; it leaves the published
hybrid and chains intact.

The transformed posterior correlation between ln(A_s) and ln(1+b1) is -0.9721;
its correlation-matrix condition number is about 256. Cosmoprimo's inspected
`emulators/tools/space.py` and `engines.py` implement posterior-covariance
rotation and whitening, while `mlp.py` supports Sobol designs. fkPT2 currently
uses a correlated Gaussian training design and a covariance-based trust gate,
but the neural-network inputs receive only separate mean/standard-deviation
normalization. A full rotation in suitable transformed parameters is an
additional training improvement. Nonlinear input transforms must also be
represented consistently in the C exporter and predictions.

Recommended implementation order:

| Change | Purpose and qualification |
| --- | --- |
| Posterior-based training, input whitening and additional tail targets | Reuse the completed chains to design a new training region, add direct GSM labels near its boundary and test wider proposal regions. Freeze each trained model before production sampling; retain the full priors and direct fallback wherever accuracy remains unvalidated. |
| Emulate cosmology-dependent CLPT coefficient tables | Follow [desilike's PT-only example](https://desilike.readthedocs.io/en/latest/user/getting_started.html), keeping nuisance assembly outside the expensive emulator. In fkPT2 the correlation and unnormalized velocity moments contain explicit bias coefficients; the normalized moments and final Gaussian-streaming prediction are nonlinear, so the full GSM cannot be treated as a polynomial in bias or EFT parameters. Measure the remaining streaming cost. |
| Factor known physics and fit residuals | Capse's postprocessors and Cosmoprimo's analytic scaling separate known amplitude/growth factors. Linear P(k) is proportional to A_s at fixed shape; the complete resummed CLPT/GSM prediction is not. Preserve sign-changing GSM outputs with a suitable transform, and evaluate errors with the supplied survey covariance. PCA reconstruction is already supported by fkPT2's exporter; its benefit for this small 40-component vector requires measurement. |
| Gradients and sampler efficiency | Capse/JAX differentiation and [desilike's HMC/NUTS samplers](https://desilike.readthedocs.io/en/latest/user/samplers.html) suggest improvements in effective samples per second. The current C wrapper supplies no JAX derivative rule; the complete likelihood needs consistent gradients and a valid treatment of the direct-fallback boundary. Batch prediction already exists, so batching alone is not a new capability. |

The first experiment should therefore retrain the GSM surrogate with improved
posterior coverage while retaining C inference. Compare fallback counts,
covariance-weighted prediction errors, paired posterior shifts and ESS per
second against the saved baseline. The source audit and existing timings do
not establish a new speedup for any of these proposed changes.

#### Posterior-based training with additional tails

`posterior_train.py` implements posterior-based design and full affine input
whitening while retaining the existing C binary format and native CLASS/GSM
solver. Its reference is the completed direct chain in `cmass_ngc_long`.
The measurements, covariance, priors, AP geometry, estimator convention,
proposal and starting points retain their established definitions.

```sh
OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 \
python3 examples/gsm_emulator_mcmc/posterior_train.py \
  --reference work/boss_dr12/cmass_ngc_long \
  --reuse-targets work/boss_dr12/cmass_ngc_final/training_observed.npz \
  --output work/boss_dr12/cmass_posterior_training_v2 \
  --comparison work/boss_dr12/cmass_ngc_whitened \
  --samples 6144 --validation-samples 384 \
  --workers 8 --chains 8 --steps 12800 --burn 2000 --run-mcmc
```

This example additionally uses SciPy's scrambled Sobol design and normal
inverse CDF. The original measured-data preparation and reference fit must
already exist. Omit `--run-mcmc` to stop after preparing and validating the new
model. Generation checkpoints can be resumed with the identical command.
Preparation identity checks reject changes to the inputs, design, training
options or source code within an existing output directory.

The 6,144 fresh targets comprise 1,536 jittered posterior draws, 1,536 jittered
draws from the original fallback region, 2,048 samples from a broader bounded
Gaussian and 1,024 Sobol shell points. The Gaussian and shell use principal
coordinates of the completed posterior. Designs respect the full prior box
and an outer training radius of 6.5; they impose no new inference prior.
The original 1,024 labelled targets are reused, giving 7,168 examples before
the independent training/validation/test split. Every fresh label is a native
CLASS/GSM calculation followed by the established AP and binning operator.

For training inputs `x`, normalization uses means and standard deviations from
**training rows only**, then applies a full matrix `M` such that the training
covariance of `((x - mean) / std) @ M` is the identity. These are physical-input
affine coordinates; they differ from the existing log/log1p sampler
coordinates. Export replaces the first weight matrix `W` with `M @ W`.
The C runtime therefore reproduces the trained network without a new input
transform, ABI change or extra matrix multiplication at inference. Re-export
uses the original JSON weights and folds the matrix once. Metadata records the
preconditioner and that it has been folded.

Standalone training also supports this option:

```sh
python3 -m fkpt2_emulator train training.npz gsm.fkem --whiten-inputs
```

The new fixed trust ellipsoid is centered on the posterior mean, uses the full
posterior covariance in dimensionless physical inputs and has radius 5.5.
Direct fallback remains active outside it under the complete original priors.
The radius is fixed before the new production chains. The network has three
128-unit gated hidden layers per multipole.

Before sampling, the runner checks covariance-weighted errors on the held-out
test split and on 384 separately seeded stress targets. Within the trust region,
the maximum squared covariance distance must remain below 0.1. Four fresh direct
likelihood evaluations must replay their cached reference values to 1e-8.
Paired likelihood reweighting on the reference draws must give absolute mean
parameter changes below 0.02 posterior standard deviations. Failing these gates
stops the workflow before MCMC. The independent production chains then test
constraints and coverage beyond this development reference.

Both production methods use eight chains of 12,800 steps, burn 2,000, eight
workers, the old frozen proposal and common starting points. Their random
streams are independent across methods and chains. Fresh direct GSM runs first,
then the new hybrid. Preparation and sampling costs are recorded separately.
Because the training region uses an existing direct posterior, the report also
records the historical cost of acquiring that posterior and its preparation.
The speedup with a posterior already available and the cost including that
historical acquisition are distinct accounting cases.

#### Completed posterior-trained CMASS comparison

The posterior-trained model completed fresh direct and hybrid fits in
`work/boss_dr12/cmass_ngc_whitened/`, with eight independent chains of 12,800
steps per method and 2,000 discarded steps. Each method retained 86,400 draws.
The native solver binary, measured data, covariance, priors, observation
operator, proposal and starting points match the established CMASS analysis.
The two methods use independent random streams. There is no production
adaptation of the model or trust region.

The resulting medians and equal-tailed 68% intervals are:

| Parameter | Fresh direct CLASS + GSM | Posterior-trained C emulator/fallback |
| --- | --- | --- |
| h | 0.70253 [0.68610, 0.71933] | 0.70230 [0.68593, 0.71950] |
| omega_b | 0.022378 [0.022004, 0.022745] | 0.022363 [0.022012, 0.022726] |
| omega_cdm | 0.12391 [0.11354, 0.13479] | 0.12398 [0.11384, 0.13511] |
| 10^9 A_s | 1.462 [1.190, 1.827] | 1.446 [1.187, 1.802] |
| b1 | 1.438 [1.156, 1.721] | 1.453 [1.177, 1.730] |
| b2 | 2.492 [-0.486, 6.372] | 2.515 [-0.432, 6.445] |
| sigma-squared EFT | 42.88 [13.29, 79.47] | 43.12 [13.86, 78.15] |

These are conditional on the same massless-neutrino, fixed-tilt,
positive-dispersion model. The largest median difference is 0.05693 sigma
(b1), and interval-width ratios span 0.9633--1.0103. Every marginal median
passes the optional 0.1-sigma check. The largest difference is 1.70 combined
ArviZ median Monte Carlo errors; it is compatible with finite-chain variation.

| Method | Maximum rank R-hat | Minimum bulk ESS | Minimum tail ESS |
| --- | --- | --- | --- |
| Fresh direct | 1.00491 | 1,913 | 2,675 |
| Posterior-trained hybrid | 1.00582 | 1,741 | 2,178 |

Paired likelihood reweighting on the **fresh** direct draws estimates maximum
absolute median and mean changes of 0.000915 and 0.000373 sigma, respectively.
The median estimates use the inverse empirical CDF, as in the earlier noise
analysis. Estimated simultaneous 95% residual intervals include zero for all
seven parameters for circular-block lengths 256, 512 and 1,024, with 512
bootstrap replicates per length. The weight-concentration fraction is
0.999942; this is distinct from the MCMC ESS above. Four fresh direct and four
fresh hybrid log densities replay exactly. At 475 of the 86,400 fresh direct
draws, the hybrid uses exact fallback. The maximum absolute log-density ratio
is 0.07398.

Measured sampling costs, with eight workers for every sampler:

| Method | Seconds | Minutes | Native CLASS/GSM calls | Native fraction of all likelihood calls |
| --- | --- | --- | --- | --- |
| Fresh direct | 8,739.91 | 145.67 | 73,387 | 71.66% |
| Previous hybrid, archived long run | 3,529.60 | 58.83 | 23,419 | 22.87% |
| Posterior-trained hybrid | 379.40 | 6.32 | 2,512 | 2.45% |

Every sampler made 102,408 likelihood calls. Sampling is **23.04x faster than
the fresh direct fit**. Relative to the archived hybrid, native fallback calls
fall by **89.27%** and measured sampling time falls by **9.30x**. The archived
and fresh measurements were separate executions; the primary direct/hybrid
comparison is the new sequential pair. The fresh pair's approximate calendar
times, 8,740.06 s and 379.41 s, closely match its active-system timers.
Acceptance rates were 19.9--21.9% for direct and 20.4--21.9% for the hybrid.

Preparation accounting matters for a posterior-based design:

| Cost | Seconds | Minutes |
| --- | --- | --- |
| Fresh target generation, including checkpoint re-read | 766.94 | 12.78 |
| Whitened neural training | 314.60 | 5.24 |
| Independent stress-target generation | 45.18 | 0.75 |
| Total current measured preparation and model setup | 1,142.50 | 19.04 |
| New hybrid fit plus current preparation | 1,521.90 | 25.37 |
| Historical reference-posterior acquisition and its preparation | 10,658.25 | 177.64 |
| New fit plus current preparation and historical acquisition | 12,180.16 | 203.00 |

With the reference posterior already available, including current preparation
gives **5.74x** acceleration relative to fresh direct sampling. Charging the
historical acquisition as well gives **0.718x**, so this measured workflow
offers no one-fit cold-start saving when that long reference chain must first
be acquired. Later fits can amortize that acquisition and the trained model.
The current preparation ledger includes observation conversion and validation,
including a 6.17 s report-serialization attempt. The corrected report reused
the same targets and weights; production sampling started only after all
validation gates passed. Preparation history and the original driver source
preserve this provenance.

The new serial likelihood medians are 0.7362 s for direct and 45.19
microseconds for the hybrid callable. Its total 200-call cost is 12.56 s
because some benchmark points require fallback. The measured MCMC times
include those routes and are the relevant fit costs.

For the trained model, C and training-side NumPy predictions agree to maximum
absolute error 5.6e-17 over all 597 held-out points. The training-input
covariance after whitening differs from the identity by at most 3.2e-15.
Fresh posterior spot checks at 32 draws give maximum squared covariance
distance 0.0001923 and maximum absolute log-likelihood difference 0.02864;
one point uses exact fallback. Combined numerical refinement gives squared
covariance distances 0.0001124 at the pilot and 0.0001293 at the new direct
median. These validate the approximation and numerical settings for the stated
GSM model, without testing additional theory or observational systematics.

Postprocessing commands are:

```sh
PYTHONPATH=work/boss_dr12/analysis-deps \
python3 examples/gsm_emulator_mcmc/diagnose_chains.py \
  --comparison work/boss_dr12/cmass_ngc_whitened
OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 \
python3 examples/gsm_emulator_mcmc/sampling_noise.py \
  --comparison work/boss_dr12/cmass_ngc_whitened \
  --output work/boss_dr12/posterior_study/noise --replicates 512
OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 \
python3 examples/gsm_emulator_mcmc/validate_cmass.py \
  --module-dir build/emulator-class-module \
  --comparison work/boss_dr12/cmass_ngc_whitened \
  --output work/boss_dr12/cmass_ngc_whitened/additional_validation.json
python3 examples/gsm_emulator_mcmc/compare_training.py \
  --reference work/boss_dr12/cmass_ngc_long \
  --comparison work/boss_dr12/cmass_ngc_whitened \
  --training work/boss_dr12/cmass_posterior_training_v2 \
  --output work/boss_dr12/posterior_study
```

The study directory contains combined constraint and runtime/call-count CSVs,
`comparison.json`, and `training_runtime_comparison.png`. The fit directory
contains both fresh chains, its parameter CSV, independent diagnostics,
numerical checks, prediction/trace/runtime figures and source/hash snapshots.
All **47 targeted tests** pass: eleven C-emulator, ten sampler, five
checkpoint/bootstrap/posterior-design, thirteen measured-data and eight
observation/independent-CLASS geometry tests.

#### BOSS estimator and templates

The [measurement paper](https://arxiv.org/html/1607.03148) defines a Landy-Szalay
estimator dividing by `RR(s,mu)` **within angular cells**, followed by uniform
Legendre projection. In this convention the pair window has already been
removed. A second multiplication by RR window multipoles would double-count
the mask. For this estimator the template therefore uses `window.kind=identity`
and records `window_convention=ls_angular_corrected`. This does not assert that
all residual integral-constraint or wide-angle effects vanish. Use an actually
calibrated response matrix when such a response is supplied, with matching
measurement metadata. The loader rejects adding the synthetic Gaussian or RR
mask to angular-cell-corrected measurements.

The input-dependent templates are
[boss_z1.template.json](../examples/gsm_emulator_mcmc/boss_z1.template.json) and
[boss_z3.template.json](../examples/gsm_emulator_mcmc/boss_z3.template.json), with
matching metadata templates. They describe **separate** effective-redshift fits
at 0.38 and 0.61, using observed monopole/quadrupole bins of width 5 Mpc/h over
20--130 Mpc/h. They do not implement a joint z1+z3 posterior or its nuisance
parameter/cross-covariance assumptions.

Each template varies `class.h`, `class.omega_b`, `class.omega_cdm`, `class.A_s`,
`clpt_b1`, `clpt_b2` and `s2eft`. The amplitude's `log_uniform` prior in `A_s`
is equivalent to uniform `ln(10^10 A_s)` over [2,4]. The BBN prior is Gaussian
with mean 0.02237 and sigma 0.00037 as in the PDF's Table 2; the training box
truncates it at six sigma. The template fixes `n_s=0.97` and local Lagrangian
tidal/derivative biases to zero. The comparison model uses massless neutrinos,
`N_ncdm=0, N_ur=3.046`: the present nonlinear GSM displacement kernels do not
support the paper's fixed `omega_ncdm=0.00064`. The CLASS interface enforces
that restriction. The measured fiducial geometry remains independently declared
and can contain one thermal massive species. Fast background geometry support
does not add massive-neutrino nonlinear GSM kernels. This is a documented
model difference from the paper, not an exact reproduction of it.

The raw grid is 10--180 Mpc/h with spacing 0.5 Mpc/h. The large training design
and four 128-node hidden layers are a starting configuration, not a trained or
validated BOSS model. Validate the underlying CLASS/CLPT/GSM integration settings
for the observational precision before committing to an expensive training run.
All parameters not listed as varying remain fixed and are saved in the report.

#### Supply an aligned measurement bundle

The NPZ contract is deliberately explicit:

| Key | Required content |
| --- | --- |
| `s` | Centers inside each observed radial bin, in Mpc/h_fid |
| `bin_edges` | Explicit increasing edges, length `len(s)+1` |
| `ells` | Observed multipole order |
| `data` | Vector: all bins of the first ell, then all bins of the next ell |
| `covariance` | Full covariance in exactly the same vector basis |
| `metadata` | Scalar JSON string with label, source, effective redshift, fiducial CLASS cosmology, units, ordering, statistic and estimator/window convention |

The metadata templates specify every required field. No pickle is loaded.
`statistic="s2xi"` is also supported: the loader divides the data by the declared
centers squared and transforms **both** covariance axes, to canonical `xi`.
The loader verifies covariance shape, finiteness, symmetry and positive
definiteness without symmetrizing or regularizing it. It also checks the
operator's full bin/multipole basis, redshift and fiducial geometry. Measured
window hashes can be pinned with `window_sha256` in the metadata.

For already aligned text files, `pack_survey.py` makes and validates a bundle:

```sh
python3 examples/gsm_emulator_mcmc/pack_survey.py \
  --data /path/to/matched_s_xi0_xi2.txt \
  --covariance /path/to/matched_covariance.txt \
  --bin-edges /path/to/explicit_bin_edges.txt --ells 0 2 \
  --metadata /path/to/verified_boss_z1_metadata.json \
  --likelihood hartlap --mocks 1000 \
  --output work/boss_dr12/prepared/boss_z1.npz
```

The data table has `s, xi0, xi2` columns. Verify the mock count and metadata
against the actual covariance provider; 1000 is the paper's choice, not a
default for every BOSS release. The packer rejects mismatched data/covariance
dimensions and does not infer a rebinning. Apply cuts, units, ordering and
estimator responses consistently before packaging. The existing square-matrix
interface requires a matched input/output radial basis; responses depending on
additional model scales require that basis to be extended.

Copy/edit the appropriate fitting template, keeping its relative paths valid,
then preflight it before training:

```sh
python3 examples/gsm_emulator_mcmc/run.py \
  --config examples/gsm_emulator_mcmc/boss_z1.template.json --check-inputs
python3 examples/gsm_emulator_mcmc/run.py \
  --config examples/gsm_emulator_mcmc/boss_z1.template.json \
  --module-dir build/emulator-class-module --output work/boss_dr12/fit_z1
```

These commands require the **actual matched input bundle**, which is absent.
Missing/invalid survey inputs fail before dataset generation. There is no mock
fallback. The z3 template works in the same way. `--add-noise` is rejected in
measured-data mode.

#### Covariance policy, priors and validation

Choose an explicit `survey_data.likelihood`: `gaussian` uses the supplied
covariance unchanged; `hartlap` scales its precision by `(Nmock-p-2)/(Nmock-1)`;
`sellentin_heavens` uses `-Nmock/2 log(1+chi2/(Nmock-1))` with the unscaled sample
covariance. The last two policies are alternatives, never combined. See
[Hartlap et al.](https://arxiv.org/abs/astro-ph/0608064) and
[Sellentin & Heavens](https://academic.oup.com/mnrasl/article/456/1/L132/2589782).
These formulas assume the corresponding covariance-estimation conditions;
they are not automatic corrections for regularized or otherwise calibrated
covariances. A declared mock count must agree with the bundle metadata.

Additional Gaussian/log-uniform priors are evaluated identically by the direct
and emulator likelihoods, including worker processes. Proposal calibration
includes Gaussian prior curvature. Constant normalization terms independent of
model parameters are omitted; the example is not an evidence calculation.

For measured data the runner writes `pre_sampling_validation.json` and stops
before MCMC if held-out emulator errors or operator quadrature/grid checks
exceed the configured thresholds (defaults 0.1 and 0.01 in squared covariance
distance). Successful runs save the constraints, interval-width ratios, median
shifts, MC errors, diagnostics, input hashes and full likelihood/MCMC/preparation
timings. The covariance already lives in observed data space and is not
convolved a second time. There is no parameter-recovery claim for real data.

Thirteen measured-input/statistical tests, the sampler tests and independent CLASS
geometry checks pass. A native external-file workflow smoke run with an explicit
matrix and Hartlap/Gaussian priors was also exercised using a **synthetic test
fixture**, stored in `work/survey_data_validation/`. Its short chains and reduced
training deliberately do not establish accuracy or convergence and are not BOSS
results. The default accuracy gate must remain enabled for scientific fits.

```sh
make test-survey-data test-emulator-mcmc
python3 tests/test_observation_operator.py --class-dir build/emulator-class-source
```

## Export a 3ptWL-mod model

Run upstream's training workflow to obtain its saved weights JSON, then:

```sh
python -m fkpt2_emulator export wlcf_cosmology_emulator_weights.json wlcf.fkem
```

Both `sklearn_by_moment` states and single-network states are supported,
including upstream target transforms and single-network PCA. Load `wlcf.fkem`
with `fkpt2.Emulator` and use `predict`. Its metadata preserves the angular
grid, moments, and target representation. `gsm()` rejects this vector model.

## Likelihood and MCMC

Create the likelihood once so that the covariance is factorized only once:

```python
import emcee
import numpy as np
import fkpt2

emu = fkpt2.Emulator("gsm.fkem")
# data and covariance must match the stored multipole-major output order.
likelihood = emu.likelihood(data, covariance, indices=selected_indices)
rng = np.random.default_rng(12345)
nwalkers = max(32, 2 * len(emu.parameter_names))
p0 = rng.uniform(emu.bounds[:, 0], emu.bounds[:, 1],
                 size=(nwalkers, len(emu.parameter_names)))
sampler = emcee.EnsembleSampler(nwalkers, len(emu.parameter_names), likelihood)
sampler.run_mcmc(p0, 5000, progress=True)
chain = sampler.get_chain(discard=1000, flat=True)
```

`selected_indices` maps each observed datum to an emulator output; use it for
scale cuts and multipole selections. Omit it when all outputs are used.
The native likelihood solves with the covariance's Cholesky factor and
returns `-chi2/2`. `normalize=True` includes the Gaussian normalization.
Outside the training box it returns `-inf`, implementing a uniform box prior.
Additional cosmological or nuisance priors belong in the sampling function.

The cached likelihood assumes the predictions and measurements use the same
AP frame, binning, and window. For AP distortions, call
`emu.gsm(theta, s=observed_s, q_parallel=qpar, q_perp=qperp)` and evaluate
your likelihood on that table. As in paper section 5.2, this applies the
geometrical remapping **after** network inference. It reconstructs the angular
correlation from the trained multipoles and projects it with Gauss-Legendre
quadrature. Train on a sufficiently wide grid: AP remapping beyond its bounds
raises an error. Interpolation is linear; verify grid and quadrature convergence
for your observational precision. Include all relevant multipoles when doing AP.

Before interpreting chains, compare held-out emulator residuals with the
**observational covariance**, including `delta_xi.T @ Cinv @ delta_xi` and
parameter-recovery tests. Absolute errors are reported because relative errors
are misleading near a multipole zero crossing. Survey windows, radial bin
averaging, mock-covariance corrections, priors, and chain-convergence assessment
remain analysis-specific.

## Native C API and format

Include [fkpt2_emulator.h](../include/fkpt2_emulator.h) and link `libfkpt2.a`.
`fkpt2_emulator_load` owns the network; `fkpt2_emulator_get_info` exposes its
dimensions and grid. Allocate parameter/output arrays and `workspace_size`
doubles, then call `fkpt2_emulator_predict` repeatedly. Release the model with
`fkpt2_emulator_free`. See the
[native client](../main/emulate.c) and [API probe](../tests/fixtures/emulator/probe.c).
`fkpt2_emulator_gaussian` also accepts externally transformed predictions.

The `.fkem` format starts with `FKPT2NN\0` and eight little-endian uint32
fields: version (1), observable kind, parameter count, output count, network
count, separation count, multipole count, target-transform ID. A float64 target
floor and length-prefixed UTF-8 JSON metadata follow. Each parameter stores a
length-prefixed name and four float64 values: lower/upper bounds, mean, and
standard deviation. Next come output means, standard deviations, scales,
the separation grid, and uint32 multipoles. Each network stores uint32 output
offset and layer count. A layer stores uint32 input/output widths and activation
ID, then its input-major weight matrix and biases; gated layers additionally
store beta and gamma vectors. All floating-point values are IEEE-754 float64.

The loader checks dimensions, finite values, positive scales, disjoint complete
output coverage, parameter uniqueness, allocation limits, truncation, and trailing
bytes. Format version changes are rejected. Model files are limited to 600 MB
and 64 million floating-point coefficients.

## Gradient HMC and NUTS for the optimized CMASS emulator

`python/fkpt2_hmc.py` implements HMC and slice NUTS using analytic reverse
derivatives of the portable C neural networks. It needs NumPy, a C compiler,
and the saved CMASS model/data; it does not require JAX or PyTorch.
`Emulator.vjp(theta, cotangent)` exposes the same derivative in new Cython
builds. The standalone `GradientEmulator` adapter loads just the portable C
addon, allowing the established CLASS/GSM binary to remain frozen.

The current hybrid switches to direct CLASS/GSM outside a fixed trust region.
Its switch is generally discontinuous. HMC/NUTS therefore integrate a smooth
**proposal** density: the raw observed-vector neural likelihood over the full
original prior box. They apply a separate endpoint Metropolis correction to
retain the original hybrid target. If a reversible neural transition proposes
`y` from `x`, the acceptance probability is

```text
min(1, exp[(log pi_target(y) - log pi_neural(y))
         -(log pi_target(x) - log pi_neural(x))]).
```

The current target score is cached. Candidate endpoints outside the trusted
region trigger the original native fallback. Trajectories can cross that
region without differentiating GSM or the switch. Raw neural predictions in
unvalidated tails are used only to propose moves, and the correction tests
their endpoints. This preserves the hybrid target and its full priors; it does
not remove the emulator's small approximation inside the validated region.
The optional `--target direct` corrects endpoints against direct GSM everywhere
and consequently incurs more native calls.

The slice sampler follows [Hoffman and Gelman (2014), Algorithm 6](https://jmlr.org/papers/volume15/hoffman14a/hoffman14a.pdf),
including stopped-subtree exclusion, within-subtree reservoir selection and
the top-level Metropolized selection. The reversible cheap-kernel endpoint
correction is described by [Lykkegaard et al. (2022)](https://arxiv.org/abs/2202.03876).

Sampling coordinates apply the established log(A_s) and log1p(b1) transforms,
then a logit map of each full-prior interval, then full covariance whitening.
The density includes the exact Jacobian and its analytic gradient. The metric
is fixed from an archived posterior before warmup. Dual averaging adapts each
chain's step size during warmup and freezes it for production. HMC randomizes
trajectory duration over 0.75--1.25 times the requested duration (default 2);
NUTS defaults to maximum tree depth 9. Both default to target acceptance 0.85.

Run the matched comparison sequentially, with equal worker counts:

```sh
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
python examples/gsm_emulator_mcmc/sample_saved.py \
  --baseline work/boss_dr12/cmass_ngc_whitened \
  --output work/boss_dr12/cmass_hmc_metropolis \
  --module-dir build/emulator-class-module \
  --chains 8 --workers 8 --steps 7500 --burn 1500 --seed 20261129 \
  --checkpoint-steps 500
python examples/gsm_emulator_mcmc/run_hmc.py \
  --baseline work/boss_dr12/cmass_ngc_whitened \
  --metric-chain work/boss_dr12/cmass_ngc_long/direct_chain.npz \
  --output work/boss_dr12/cmass_hamiltonian \
  --module-dir build/emulator-class-module \
  --chains 8 --workers 8 --draws 6000 --warmup 1500 --seed 20261129 \
  --target-accept 0.9
python examples/gsm_emulator_mcmc/compare_hmc.py \
  --metropolis work/boss_dr12/cmass_hmc_metropolis \
  --hamiltonian work/boss_dr12/cmass_hamiltonian \
  --output work/boss_dr12/hmc_study \
  --long-reference work/boss_dr12/cmass_ngc_whitened \
  --analysis-deps work/boss_dr12/analysis-deps
```

ArviZ is needed only for the last command; omit `--analysis-deps` when it is
installed normally. Use new output directories for a new experiment; inputs,
source snapshots and hashes are frozen. Completed Hamiltonian chains can be
reused by repeating the same command. A partial Hamiltonian chain is not
resumable; interrupted timing ledgers require an audit and a new measured run.
Metropolis checkpoints retain their established exact resume support.

Each method retains 48,000 physical draws after discarding 1,500 steps per
chain. The report includes rank R-hat, bulk/tail ESS, Monte Carlo errors of
medians and interval endpoints, per-parameter ESS/s, native fallback counts,
gradient evaluations, production divergences and NUTS depth limits. ESS/s uses
the full sampling wall time, including warmup and worker startup. The reused
model training, posterior acquisition, metric setup and compilation are
reported separately; these are repeated-fit sampling measurements.

Before sampling, 64 posterior points and 16 full-prior tail points must pass
forward-parity, physical-log-density parity and transformed-gradient checks.
The production CMASS forward predictions match the frozen native evaluator
exactly at all 80 points. The largest physical log-density difference is
5.68e-14 and the largest scaled central-difference gradient error is 1.11e-7.
The smooth proposal must cover every original prior interval; incompatible
model bounds are rejected before sampling.

### Completed matched Hamiltonian comparison

The commands above completed four sequential methods, each with eight workers,
eight chains, 1,500 discarded steps and 6,000 retained steps per chain. All use
the established massless-neutrino, fixed-n_s LCDM model, BBN/log-amplitude
priors, positive EFT dispersion, CMASS NGC measurement/covariance and observed
AP/binning convention. The release's estimator-corrected angular mask still
uses the documented identity residual window. Neural weights and the numerical
CLASS/GSM binary remain unchanged. HMC/NUTS target acceptance was 0.9; their
fixed metric came from the same archived direct posterior used to design the
optimized emulator, not from the fresh timed reference fit.

| Method | Sampling seconds | Minimum bulk ESS | Minimum tail ESS | Minimum bulk ESS/s | Minimum tail ESS/s | Native CLASS/GSM calls |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Direct GSM, Metropolis | 6,027.78 | 935 | 1,426 | 0.155 | 0.237 | 42,848 |
| Optimized hybrid, Metropolis | 275.42 | 899 | 850 | 3.265 | 3.085 | 1,530 |
| Optimized hybrid, HMC | 51.82 | 10,771 | 6,635 | 207.855 | 128.030 | 220 |
| Optimized hybrid, slice NUTS | 71.10 | 8,711 | 4,498 | 122.515 | 63.267 | 272 |

ESS/s uses total method wall time including discarded warmup and process
startup. Each minimum is taken over the seven parameters, so the limiting
parameter can differ by method. Median parameter bulk ESS/s is 0.230, 5.257,
744.775 and 334.904, respectively. HMC's negative autocorrelations allow some
parameter ESS values to exceed the 48,000 retained draws.

HMC is the most efficient of these tested settings: its minimum bulk ESS/s is
63.66 times hybrid Metropolis, while its measured sampling time is 5.31 times
shorter. Relative to direct Metropolis, its sampling time is 116.32 times
shorter. NUTS gives 37.52 times hybrid Metropolis's minimum bulk ESS/s and
3.87 times shorter sampling time (84.78 times shorter than direct). Comparing
the same parameter individually, bulk ESS/s improvements over hybrid
Metropolis range from 41.1--254.1 for HMC and 24.2--92.7 for NUTS. These are
measurements of these four runs, not universal sampler speed guarantees.

Medians and equal-tailed 68% intervals are:

| Parameter | Direct Metropolis | Hybrid Metropolis | Hybrid HMC | Hybrid NUTS |
| --- | --- | --- | --- | --- |
| h | 0.70330 [0.68694, 0.71966] | 0.70190 [0.68610, 0.71900] | 0.70240 [0.68611, 0.71957] | 0.70246 [0.68619, 0.71962] |
| omega_b | 0.022383 [0.022015, 0.022738] | 0.022361 [0.021988, 0.022744] | 0.022373 [0.022004, 0.022742] | 0.022371 [0.022003, 0.022741] |
| omega_cdm | 0.12425 [0.11447, 0.13479] | 0.12420 [0.11415, 0.13500] | 0.12406 [0.11410, 0.13480] | 0.12401 [0.11407, 0.13496] |
| 10^9 A_s | 1.4501 [1.1786, 1.8191] | 1.4634 [1.1932, 1.8196] | 1.4640 [1.1929, 1.8269] | 1.4666 [1.1900, 1.8282] |
| clpt_b1 | 1.4474 [1.1579, 1.7318] | 1.4359 [1.1531, 1.7247] | 1.4367 [1.1552, 1.7188] | 1.4355 [1.1522, 1.7227] |
| clpt_b2 | 2.4387 [-0.5999, 6.2385] | 2.4311 [-0.5409, 6.3920] | 2.3856 [-0.5529, 6.3160] | 2.3966 [-0.5673, 6.2489] |
| s2eft [(Mpc/h)^2] | 42.678 [11.907, 78.613] | 42.955 [12.978, 78.455] | 42.968 [12.880, 78.549] | 42.622 [12.591, 78.896] |

The largest marginal median differences from the fresh direct run are 0.05450
sigma for HMC and 0.05070 sigma for NUTS. Their interval-width ratios relative
to direct span 0.9820--1.0226 and 0.9940--1.0283. Differences of the medians
reach 2.29 and 2.11 combined median Monte Carlo errors, respectively, across
seven comparisons; these pointwise error scales are not a global equivalence
test. HMC and NUTS agree with the archived longer direct reference to within
0.03358 and 0.03010 sigma, or 1.33 and 1.15 combined median Monte Carlo errors.

Maximum rank R-hat is 1.01044 for fresh direct Metropolis, 1.00516 for hybrid
Metropolis, 1.00061 for HMC and 1.00040 for NUTS. The fresh direct b2 marginal
narrowly misses the strict 1.01 check; the JSON records that failed check rather
than labeling all chains converged. Its finite sampling precision limits this
fresh constraint comparison. The longer archived direct check has maximum
rank R-hat 1.00491 and uses the same model, priors and covariance. It is a
secondary constraint check; its older runtime is not substituted into the
fresh timing comparison.

There are **zero production divergences** for both Hamiltonian methods and
zero NUTS depth-limit hits. Their warmup trajectories contain 6 and 5
divergences, respectively, before step sizes are frozen. Production mean
neural acceptance is 0.9173 for HMC and 0.9036 for NUTS. Endpoint correction
acceptance, conditional on a changed neural candidate, is 99.9887% and
99.9937%. Native calls include 46/51 warmup fallbacks and 174/221 production
fallbacks. HMC uses 622,372 gradient evaluations and 54,848 endpoint scores;
NUTS uses 941,936 gradients and 59,018 endpoint scores, including warmup and
initialization. Both Metropolis methods make 60,008 likelihood calls. Thus
fallback fractions have different denominators across sampler families.

The new Hamiltonian setup/compilation/gradient checks cost 0.658 s. Reusing the
trained model and posterior metric gives totals of 52.48 s (HMC) and 71.76 s
(NUTS), including this setup. Charging the archived 1,142.50 s model preparation
as well gives 1,194.98 s and 1,214.26 s, or 5.04x and 4.96x speedups against
the fresh direct sampling time. Charging the historical 10,658.25 s posterior
acquisition too gives 11,853.24 s and 11,872.52 s (0.509x and 0.508x). These
are explicit accounting cases, not a new cold-start experiment; the direct
Metropolis run also reuses its calibrated proposal. The large sampling and
ESS/s gains describe inference with existing trained weights and a metric.

Results are in `work/boss_dr12/hmc_study/comparison.json`, `constraints.csv`,
`efficiency.csv`, `constraints.png` and `efficiency.png`. Four trusted and four
fallback-side retained points per method replay to within 3.56e-15 in physical
log density. A separately compiled probe exercises the actual new Cython VJP
on 63 CMASS points and matches the standalone C gradient exactly.

The launch provenance check detected a training-only helper edit adding a
GSM/vector output option. An AST comparison confirms identical code outside
`train_dataset`; no training/export calls occur during this benchmark. Saved
weights, inference sources and the numerical binary remain identical. Both
helper versions and this audit are recorded. The current saved-model driver
records unused training-helper versions separately and refuses to overwrite
executed source snapshots with a changed driver. The actual Metropolis driver
used for these measurements remains archived alongside its chains.

The native reverse API is `fkpt2_emulator_vjp`; allocate the number of doubles
returned by `fkpt2_emulator_vjp_workspace_size`. Its output is the physical
parameter derivative of `dot(cotangent, prediction)`, including input whitening,
PCA, target decoding and all network heads. It uses private scratch memory,
does not allocate, and preserves the read-only shared model. ReLU and clamped
positive targets use derivative zero at the kink. The optimized CMASS model
uses smooth gated activations and asinh target decoding.

## Validation

```sh
make test-emulator
```

Tests compare C predictions with independent NumPy equations for every
activation and transform, separate networks and PCA, native C and streaming
CLI calls, non-diagonal covariance likelihoods, concurrent predictions, AP
projection, domain rejection, and corrupt files. A small learned-activation
training test verifies held-out predictions and disjoint data partitions.

`make test-emulator-mcmc` also checks native reverse derivatives for every
activation/target transform and PCA, full prior/Jacobian gradients, leapfrog
reversibility, correlated-Gaussian recovery, and corrected HMC/NUTS recovery
of an analytically known discontinuous target.

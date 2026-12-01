# fkPT2

[![Read the Docs build status](https://app.readthedocs.org/projects/fkpt2/badge/?version=stable)](https://fkpt2.readthedocs.io/en/stable/)
[![GitHub release v0.1.0](https://img.shields.io/badge/release-v0.1.0-blue?logo=github)](https://github.com/rodriguezmeza/fkPT2/releases/tag/v0.1.0)
[![Zenodo DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24561874.svg)](https://doi.org/10.5281/zenodo.24561874)
[![GitHub Actions tests](https://github.com/rodriguezmeza/fkPT2/actions/workflows/tests.yml/badge.svg?branch=main&event=push)](https://github.com/rodriguezmeza/fkPT2/actions/workflows/tests.yml)

fkPT2 computes one-loop redshift-space power spectrum multipoles from a
linear spectrum. It supports ΛCDM, Hu–Sawicki f(R) gravity, DGP gravity,
fast Symmetron power spectra, and massive-neutrino cosmologies.
Its CLPT and Gaussian Streaming Model addons
compute real-space correlations and redshift-space correlation multipoles.

**Development status (1 December 2026):** this checkout contains unreleased
emulator, inference, and model work. The fkPT2 repository and validation are
**public**. The public PyPI release, stable documentation, and Zenodo archive
are distinct snapshots; installing a release does not install uncommitted
changes from this checkout. See the [public validation and release
guide](docs/release_readiness.rst).

The [internal power-spectrum assessment](docs/internal_power.rst) explains what
the native solver computes and when an external linear-spectrum provider is
needed. The [OpenMP review](docs/openmp.rst), [architecture](docs/architecture.rst),
and [inference guide](docs/inference.rst) describe concurrency, emulator validation,
likelihood conventions, and scientific limits. Use [the numerical audit](scripts/audit_numerics.py) for reproducible checks.
Detailed review reports and evidence are maintained separately from public source.

- **Author** Mario A. Rodriguez-Meza
- **Major contributor** Alejandro Aviles

For cluster analysis, see the [Perlmutter + Cobaya workflow](docs/perlmutter.md):
portable source packaging, a destination-local virtual environment, Slurm tests,
emulator training/validation, and measured BOSS CMASS examples for GSM and Symmetron.

The [Symmetron emulator → MCMC workflow](examples/symmetron_emulator_mcmc/README.md)
fits both fast `Symmetron` and `SymmetronFull` to DESI DR1 and BOSS CMASS
RSD power multipoles in separate analyses, with public-data preparation,
validation gates, Cobaya/Slurm jobs and posterior native checks.

## Install with pip

Prebuilt wheels are available for **CPython 3.9–3.15** on Linux and macOS,
for Intel and ARM. A matching wheel installs without a C compiler or GNU Make.
Install the [PyPI release](https://pypi.org/project/fkpt2/) into a virtual environment:

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install fkpt2
python -c "import fkpt2; print(fkpt2.available_models())"
fkpt2 options=print-models
```

To require prebuilt wheels for fkPT2 and its dependencies:

```sh
python -m pip install --only-binary=:all: fkpt2
```

This reports an unavailable wheel if the environment is outside the supported
matrix. Source installations require a C compiler, GNU Make, and `ar`.

The installation provides the Python interface, the `fkpt2` and
`fkpt2-emulate` commands, the default spectrum, and the tutor documentation.
The commands work from any directory; calculation outputs go to the current
directory's `Output/` by default. For an editable development installation,
use `python -m pip install -e .`. See the
[installation guide](https://fkpt2.readthedocs.io/en/stable/installation.html)
for platform compatibility, source installations, and build options.

## Install the development checkout

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install .
# Or, for development:
python -m pip install -e .
fkpt2 options=make-info
fkpt2 options=AI-tutor --backend offline --no-chats --ask "Which papers should I cite?"
```

Clone the public fkPT2 repository and run these commands from its root.
No PyPI upload is needed to enable pip installation from source. Public CI
and documentation hosting are described in the
[release guide](docs/release_readiness.rst). Source builds require a C compiler,
GNU Make, and `ar`; prebuilt wheels are platform and Python ABI specific.

## Build and run

Use GNU Make and a C compiler. The [installation guide](https://github.com/rodriguezmeza/fkPT2/blob/main/docs/installation.rst)
covers compiler selection, the native static library, and optional build settings.

```sh
git clone https://github.com/rodriguezmeza/fkPT2.git
cd fkPT2
make all
./fkpt2
./fkpt2 model=HS fR0=1e-5
./fkpt2 model=DGP
./fkpt2 model=Symmetron modelOptions="beta0=1,m0=1,a_ssb=0.5"
```

The default ΛCDM run uses a bundled spectrum at redshift 0.5. Supply
`fnamePS` as an explicit path or as a filename in `Input/`. Its first
two columns give `k` in h/Mpc and `P(k)` in (Mpc/h)³ at `zout`.
The default `is_PS_input_LCDM=1` applies the fkPT growth rescaling.
Use `is_PS_input_LCDM=0` for a spectrum computed for the selected model.

Parameter files accept `name = value` or `name value` and allow `#` or
`%` comments. Command-line values override the file, as in
`./fkpt2 run.ini fR0=1e-6`. The results go to `rootDir` (default
`Output`), which contains `rsd_multipoles.txt` and the resolved settings
under `tmp/`. Run `./fkpt2 --help` for settings and see the
[output guide](https://github.com/rodriguezmeza/fkPT2/blob/main/docs/outputs.rst) for table columns.

## Python and addons

The pip installation includes the Cython extension. Alternatively, build it
in place with `make fkpt2py` and set `PYTHONPATH=python` for a local run.

```python
import fkpt2

result = fkpt2.compute(fnamePS="path/to/pk.dat", model="HS", fR0=1e-5)
k, p0, p2, p4 = result.multipoles.T
```

The [Python guide](https://github.com/rodriguezmeza/fkPT2/blob/main/docs/fkpt2-python.md) covers array input, parameter files,
and results. The [addon guide](https://github.com/rodriguezmeza/fkPT2/blob/main/docs/fkpt2-addons.md) shows how to register
gravity models and diagnostics.

The [Symmetron guide](docs/fkpt2-symmetron.rst) describes `beta0`, the physical
mass `m0` in `h/Mpc`, and `a_ssb`. This fast addon uses a flat ΛCDM background,
weak coupling, and ΛCDM large-scale nonlinear coefficients. It supports
power-spectrum multipoles; full Symmetron screening, CLPT, and GSM are outside
its scope. Run `make test-symmetron` for independent growth validation.

Select `model=SymmetronFull` with the same physical parameters for full
one-loop nonlinear scalar interactions and momentum-dependent kernels.
The [full Symmetron guide](docs/fkpt2-symmetron-full.rst) explains its
equations and scope. Run `make test-symmetron-full` for validation.

## CLASS and massive neutrinos

Use `fkpt2.compute_from_class(cosmology, ...)` to generate a linear spectrum
with `classy` and pass it to fkPT2 in memory. Build with `CLASSLIBON=1` to
enable the same in-memory workflow in the C executable. The CLI and Python
can share the settings in [a combined parameter file](https://github.com/rodriguezmeza/fkPT2/blob/main/scripts/class_fkpt2.ini).

```sh
./fkpt2 scripts/class_fkpt2.ini
bash scripts/run_fkpt2_class.sh scripts/class_fkpt2.ini
```

The second command uses the standalone CLASS executable. See the
[CLASS guide](https://github.com/rodriguezmeza/fkPT2/blob/main/docs/class_workflow.rst) for setup, the direct Python runner,
and CLASS-only input files.

Use `model=FOLPSNu` with a linear cold dark matter plus baryon spectrum at
`zout`, the total matter fraction `Om`, and `modelOptions=mnu=0.4` for a
total neutrino mass of 0.4 eV. Set `is_PS_input_LCDM=0` to use the input
spectrum directly. The addon writes `cb_power.txt` and the standard
multipoles. See the [massive-neutrino guide](https://github.com/rodriguezmeza/fkPT2/blob/main/docs/fkpt2-folps-nu.rst) for
CLASS examples and the FOLPS-nu validation.

## Correlation functions and OpenMP

- Use `clpt=true` for real-space matter and biased-tracer correlations and
  Lagrangian displacement correlators. [CLPT guide](https://github.com/rodriguezmeza/fkPT2/blob/main/docs/fkpt2-clpt.md)
- Use `gsm=true` for the redshift-space correlation multipoles
  `xi0`, `xi2`, and `xi4` from the CLPT velocity moments.
  [Gaussian Streaming Model guide](https://github.com/rodriguezmeza/fkPT2/blob/main/docs/fkpt2-gsm.md)
- Train a surrogate and use `fkpt2.Emulator` for repeated GSM likelihood
  evaluations in C. [Emulator guide](https://github.com/rodriguezmeza/fkPT2/blob/main/docs/fkpt2-emulator.md)
  Run `make example-gsm-emulator` for a complete training and MCMC comparison
  with direct GSM; this example additionally requires Matplotlib.
  Use `--cosmology` in the example script to fit CLASS cosmological parameters
  together with bias and EFT parameters; see the emulator guide for setup.
  The `--survey` profile adds AP remapping, survey-window mixing and radial
  bin averaging to both likelihoods, using a labelled synthetic selection window.
  A `survey_data` configuration loads measured multipoles and a matched covariance,
  with explicit estimator/window conventions and finite-mock covariance policies.
  The documented CMASS NGC example fits seven cosmological, bias and EFT
  parameters with public data, covariance and release-supplied AP geometry.
  [Measured-data inputs and CMASS comparison](https://github.com/rodriguezmeza/fkPT2/blob/main/docs/fkpt2-emulator.md#documented-cmass-data-and-runnable-comparison)
  Longer saved-model chains support exact checkpoint continuation and a paired
  likelihood-reweighting analysis to distinguish sampling noise from emulator shifts.
  Posterior-based training adds input whitening and fresh tail targets while
  retaining C inference. [Posterior-trained CMASS results](https://github.com/rodriguezmeza/fkPT2/blob/main/docs/fkpt2-emulator.md#completed-posterior-trained-cmass-comparison)
  Gradient HMC and NUTS use the C reverse derivative and an endpoint correction
  that preserves native fallback; the runnable CMASS comparison reports
  constraints, bulk/tail ESS per second and full sampling runtime.
  [HMC/NUTS example](https://github.com/rodriguezmeza/fkPT2/blob/main/docs/fkpt2-emulator.md#gradient-hmc-and-nuts-for-the-optimized-cmass-emulator)
- Build with `make OPENMPMACHINE=1 all fkpt2py` and set `numberThreads=4`
  in a CLI or Python run to use OpenMP. [OpenMP setup](https://github.com/rodriguezmeza/fkPT2/blob/main/docs/installation.rst#openmp)

## Regression tests

The base suite compares the ΛCDM, F5, and F6 results with fkPT and checks
DGP, CLPT, GSM, and the FOLPSNu addon. Install NumPy and fetch the same
reference revision used in CI.

```sh
python3 -m pip install numpy
git clone https://github.com/alejandroaviles/fkpt.git ../fkpt-reference
git -C ../fkpt-reference checkout 6354d80a05724ce2a8c47b88720b9377c47bbdfe
make test TEST_CLASS=0 FKPT_REFERENCE=../fkpt-reference
```

The default `TEST_CLASS=auto` includes the CLASS suite when the CLASS
executable, `libclass.a`, and `classy` are available. Use `TEST_CLASS=1`
to require those dependencies. GitHub Actions exercises both `TEST_CLASS=0`
and `TEST_CLASS=1`. See the [validation guide](https://github.com/rodriguezmeza/fkPT2/blob/main/docs/validation.rst) for
the input requirements and individual test targets.

## Documentation

Ask the local tutor about the documentation, parameters, APIs, and imported
project discussions:

```sh
./fkpt2 options=AI-tutor
./fkpt2 options=AI-tutor --ask "How do I compute GSM multipoles in Python?"
./fkpt2 options=AI-tutor --backend offline
```

The default uses local Ollama with `qwen3.5:4b` after `ollama pull qwen3.5:4b`
and starting its service. Use `--backend offline` to search documentation
without a model, or `/backend offline` during a conversation. See the
[tutor guide](https://github.com/rodriguezmeza/fkPT2/blob/main/docs/ai_tutor.rst) for PDF support, private chat
imports, configuration, and source citations.

The [published fkPT2 documentation](https://fkpt2.readthedocs.io/en/stable/) covers installation,
the CLI and Python API, gravity models, and how to add models and observables.
To build the [Sphinx manual](https://github.com/rodriguezmeza/fkPT2/blob/main/docs/index.rst) locally, use Python 3.11 or newer.

```sh
python3 -m pip install -r docs/requirements.txt
make -C docs html
```

Open `docs/_build/html/index.html`. The [publishing guide](https://github.com/rodriguezmeza/fkPT2/blob/main/docs/publishing.rst)
covers Read the Docs setup. For a terminal reference, run
`man ./docs/man/fkpt2.1`.

## Citation

Cite the scientific method you actually use:

- **fkPT power spectra / redshift-space multipoles:** Rodriguez-Meza et al.,
  *fkPT: Constraining scale-dependent modified gravity with the full-shape
  galaxy power spectrum*, JCAP **03** (2024) 049,
  [doi:10.1088/1475-7516/2024/03/049](https://doi.org/10.1088/1475-7516/2024/03/049),
  [arXiv:2312.10510](https://arxiv.org/abs/2312.10510).
- **MGPT-derived add-ons, including the CLPT implementation:** Aviles,
  Rodriguez-Meza, De-Santiago and Cervantes-Cota,
  *Nonlinear evolution of initially biased tracers in modified gravity*,
  JCAP **11** (2018) 013,
  [doi:10.1088/1475-7516/2018/11/013](https://doi.org/10.1088/1475-7516/2018/11/013),
  [arXiv:1809.07713](https://arxiv.org/abs/1809.07713).
  For GSM, also cite the streaming and velocity-moment papers in the
  [reference guide](docs/references.rst). Cite both fkPT and MGPT when both
  methods contribute to your analysis.

Additional model, FOLPS-nu, CLASS, emulator-method and survey-data references
are listed in the [reference guide](docs/references.rst). Download machine-readable
metadata from [CITATION.cff](CITATION.cff) and BibTeX from
[CITATION.bib](CITATION.bib). The
[Zenodo DOI](https://doi.org/10.5281/zenodo.24561874) identifies the archived
v0.1.0 software snapshot; record the exact revision used for newer work.

The project-owned code is offered under the [MIT License](LICENSE).
The [third-party inventory](THIRD_PARTY_NOTICES.md) records bundled components
and unresolved provenance checks before public redistribution.

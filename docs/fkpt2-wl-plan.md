# WL addon design and implementation plan

Date: 2026-11-26  
Status: Proposed; no implementation is included in this document.

Implement weak lensing (WL) as an observable addon with its own numerical
context, supported by a small extension to fkPT2's preparation and
result-handling paths. The first release should reproduce scalar convergence
three-point statistics in massless, flat LambdaCDM, then establish a validated
foundation for broader cosmologies.

All modules, parameters, interfaces, and behavior described as proposed below
are future work. Existing code references describe the working tree reviewed
when this plan was prepared. Saving this plan does not implement the addon.

## 1. Scientific contract for the first release

The target is the convergence statistic described by
[Arvizu et al., arXiv:2408.16847](https://arxiv.org/abs/2408.16847): real,
parity-even multipoles $\zeta^\kappa_m(\theta_1,\theta_2)$, using Limber
projection and a local flat-sky description. The public
[paper PDF](https://arxiv.org/pdf/2408.16847) provides the reference equations.

| Capability | First release | Subsequent extension |
|---|---|---|
| Observable | Convergence 3PCF multipoles | Other projected scalar statistics |
| Cosmology | Flat LambdaCDM, massless neutrinos | Constant-w, then theory-specific extensions |
| Bispectrum | Tree-level SPT, primitive EFT, BiHalofit | General second-order kernels; eventually loop bispectra |
| Sources | One source plane or one tabulated distribution | Multiple bins and cross-bin combinations |
| Angular output | Signed, annulus-averaged multipoles | Additional binning and smoothing operators |
| Inference | Predictions usable by the existing vector emulator and Gaussian likelihood | Survey-specific WL observation models |

Spin-2 shear, map estimation, covariance estimation, intrinsic alignments, and
survey-mask corrections should be separate development tasks.

Gravity selection and bispectrum selection should remain independent:
`model=LCDM` selects the cosmology/gravity implementation; a new
`wl_bispectrum` option selects the matter-bispectrum prescription.

## 2. Execution selection

Introduce a new option with three initial values:

| Proposed setting | Execution |
|---|---|
| `observables=standard` | Today's fkPT2 calculation; default |
| `observables=wl` | WL preparation and calculation |
| `observables=standard,wl` | Both calculations, sharing the input cosmology and spectrum |

Existing `clpt` and `gsm` flags retain their current meaning within the
standard route. Requesting them with `observables=wl` should produce a clear
configuration error directing the caller to select both routes.

This selector is needed because the current [API execution path](../source/api.c)
always runs the standard solver, and [result capture](../source/results.c)
assumes every standard table exists.

The proposed flow is:

```text
flowchart TD
    A["Options, cosmology, and input spectrum"] --> B["Validate requested observables"]
    B --> C["Standard preparation and solver"]
    B --> D["WL context and background"]
    D --> E["Matter bispectrum"]
    E --> F["Lensing projection and angular moments"]
    F --> G["Two-dimensional FFTLog"]
    C --> H["Owned result tables and metadata"]
    G --> H
    H --> I["CLI, C API, and Python"]
```

The existing addon callbacks can remain the integration point. A
general-purpose dependency scheduler is unnecessary for this first extension.

## 3. Required modules

The following proposed paths are relative to the repository root. These are
planned implementation files, not files created by saving this document.

```text
addons/wl/
    addon.mk
    wl.c
    wl_internal.h
    wl_background.c
    wl_sources.c
    wl_spectrum.c
    wl_bispectrum.c
    wl_bihalofit.c
    wl_projection.c
    wl_fftlog.c
    wl_fftlog_utils.c
    wl_results.c
source/spectrum_input.c
include/fkpt2_spectrum.h
python/fkpt2_wl.py
docs/fkpt2-wl.md
tests/
    test_wl.py
    test_wl_regression.py
    test_wl_cython.py
    fixtures/wl/
```

| Component | Proposed file(s) | Responsibility |
|---|---|---|
| Addon build manifest | `addons/wl/addon.mk` | Register sources, descriptor, and optional link dependencies |
| Addon entry | `addons/wl/wl.c` | Register `fkpt2_wl_addon`; enable, validate, coordinate calculation, and export results |
| Internal types | `addons/wl/wl_internal.h` | Define configuration, input views, background tables, source tables, bispectrum provider, and scratch storage |
| Background | `addons/wl/wl_background.c` | Compute chi(z), its inverse, a(chi), and normalized growth |
| Sources | `addons/wl/wl_sources.c` | Read and normalize distributions; construct lensing efficiency q(chi) |
| Spectrum | `addons/wl/wl_spectrum.c` | Interpolate the supplied linear spectrum and evolve it from its reference redshift |
| Bispectrum | `addons/wl/wl_bispectrum.c` | Implement full cyclic SPT and primitive EFT; dispatch to the selected provider |
| BiHalofit | `addons/wl/wl_bihalofit.c` | Compute nonlinear scales, effective index, normalization, and the fitting formula |
| Projection | `addons/wl/wl_projection.c` | Integrate over triangle orientation and comoving distance |
| FFTLog | `addons/wl/wl_fftlog.c`, `addons/wl/wl_fftlog_utils.c` | Perform the double Hankel transform and annular averaging |
| Results | `addons/wl/wl_results.c` | Populate named tables, units, bin definitions, and provenance |
| Shared spectrum input | `source/spectrum_input.c`, `include/fkpt2_spectrum.h` | Provide validated raw input arrays to either execution route |
| Python helpers | `python/fkpt2_wl.py` | Reshape tables, convert angular units, select bins, and assemble inference vectors |

Numerical routines should be selectively adapted from 3ptWL-mod. Its parsers,
startup routines, global structures, and output-writing machinery should
remain outside the port.

All exported symbols should use the `fkpt2_wl_` prefix. Unique source basenames
are also important because fkPT2's [build](../Makefile) currently derives
object names from basenames.

## 4. Spectrum and source input contracts

### 4.1 Spectrum redshift

Preserve the existing convention:

$$
\text{input spectrum}=P_L(k,z_{\rm ref}),
\qquad z_{\rm ref}=\texttt{zout}.
$$

For the initial scale-independent growth model, the WL provider computes

$$
P_L(k,z)=P_L(k,z_{\rm ref})
\left[\frac{D(z)}{D(z_{\rm ref})}\right]^2.
$$

Consequently, the addon can consume spectra at either z=0 or another reference
redshift. It does not need a multi-redshift CLASS interface for this initial
scope.

The lensing source redshift must be a separate parameter. `zout` continues to
describe the supplied matter spectrum.

### 4.2 Source distributions

| Type | Input | Interpretation |
|---|---|---|
| `plane` | `wl_source_z` | A single source plane |
| `nz` | Two columns: redshift, n_z(z) | Source probability density per unit redshift |
| `nchi` | Two columns: distance, n_chi(chi) | Source probability density per unit comoving distance |

For distributed sources, require increasing coordinates, nonnegative finite
densities, and a positive normalization integral. Normalize the distribution
and record its original integral.

The conversion must include

$$
n_\chi(\chi)=n_z(z)\frac{dz}{d\chi}.
$$

A tabulated source distribution and the resulting lensing efficiency q(chi)
should have distinct names and types.

### 4.3 Units and spectrum coverage

| Quantity | Internal unit |
|---|---|
| k | h/Mpc |
| P_L | (Mpc/h)^3 |
| B_delta | (Mpc/h)^6 |
| chi | Mpc/h |
| q | Inverse comoving distance |
| ell | Dimensionless |
| theta | Radians |
| Convergence bispectrum and 3PCF | Dimensionless |

Spectrum coverage needs an explicit policy. The reviewed 3ptWL-mod
interpolation returns zero outside the supplied range. The addon should
initially reject unsupported evaluations unless the caller explicitly selects
a documented continuation or cutoff prescription.

## 5. Scientific stages and replaceable interfaces

### 5.1 Matter-bispectrum provider

The provider should accept a triangle and redshift, return
B_delta(k1,k2,k3;z), and expose its supported cosmologies and required
auxiliary quantities.

For SPT, implement the complete cyclic expression

$$
B_\delta=
2F_2(\mathbf{k}_1,\mathbf{k}_2)P_L(k_1,z)P_L(k_2,z)
+\text{cyclic}.
$$

The initial provider uses the EdS kernel approximation employed in the
reference implementation. Its interface should permit a later time- and
scale-dependent kernel without changing projection or FFTLog.

For primitive EFT, define the convention explicitly:

$$
P_L(k,z)\rightarrow
[1+\alpha_0D^2(z)k^2]P_L(k,z),
\qquad D(0)=1.
$$

`wl_alpha0` should be an explicit coefficient in (Mpc/h)^2. It must have its
own configuration field.

For BiHalofit, calculate normalization and nonlinear-scale quantities from
the same spectrum and growth provider used throughout the run. Require the
spectral index when it is needed by the fit; avoid guessing it from a table.

### 5.2 Projection

Evaluate

$$
B^\kappa_m(\ell_1,\ell_2)=
\int d\chi\,\frac{q^3(\chi)}{\chi^4}
\int\frac{d\varphi}{2\pi}
B_\delta(\ell_1/\chi,\ell_2/\chi,\varphi;z(\chi))
\cos(m\varphi).
$$

### 5.3 Angular transform

Evaluate the paper's double Hankel relation, including its angular convention
and (-1)^m factor:

$$
\zeta^\kappa_m(\theta_1,\theta_2)=
(-1)^m\int
\frac{\ell_1d\ell_1\,\ell_2d\ell_2}{(2\pi)^2}
J_m(\ell_1\theta_1)J_m(\ell_2\theta_2)
B^\kappa_m(\ell_1,\ell_2).
$$

The production output should apply the corresponding area-weighted annular
averages using explicitly recorded bin edges.

Implementation decisions should include:

- Compute all requested nonnegative moments, including odd m.
- Preserve signs throughout calculation, storage, and inference.
- Include cyclic terms before projecting the full bispectrum.
- Expose the lower radial limit and establish convergence as it decreases.
- Use explicit annular bin edges and area-weighted averages.
- Treat an optimized separable SPT calculation as a later interchangeable backend.

The supplied code uses a complementary triangle-angle convention. Its
conversion to the paper convention needs a dedicated signed-multipole test.

## 6. Required changes to existing fkPT2 components

| Existing component | Required change |
|---|---|
| [Parameter definitions](../include/run_parameters.def) and [parameter storage](../include/cmdline_data.h) | Add execution selection and WL settings using the shared parameter mechanism |
| [Preparation](../source/startrun.c) | Separate common input preparation from standard growth, no-wiggle, and loop preparation |
| [Run state](../include/global_data.h) | Carry a validated raw spectrum view and execution information |
| [Internal interfaces](../include/fkpt2_internal.h) | Declare the separated preparation and execution helpers |
| [C API execution](../source/api.c) | Dispatch requested routes inside the existing workspace guard |
| [CLI calculation and writing](../source/fkpt2.c) | Write products belonging to the selected routes |
| [Addon validation](../source/addons.c) | Check WL build availability, option consistency, and supported physics |
| [Result implementation](../source/results.c) | Support absent standard tables and owned metadata |
| [Output writer](../source/fkpt2_io.c) | Include WL conventions and distinguish spectrum redshift from source information |
| [Public result interface](../include/fkpt2.h) | Document table availability and expose result metadata |
| [Cython declarations](../python/cfkpt2.pxd) and [wrapper](../python/fkpt2.pyx) | Handle absent tables safely; expose WL tables and metadata |
| [Build settings](../addons/Makefile_addons_settings), [Makefile](../Makefile), and [packaging](../setup.py) | Add optional WL compilation, dependencies, tests, and Python helper installation |

Common preparation must initialize meaningful summary quantities even when
loop calculations are skipped. In particular, sigma8, growth, and growth rate
cannot depend on running `compute_kfunctions()`.

Existing analysis callbacks also need execution gating: some currently assume
an RSD table exists, as illustrated by the
[example diagnostic](../tests/fixtures/gravity_addon/gravity_example.c).

The current addon table-producer interface can remain intact. A result-contract
version increment should accompany the new availability and metadata
behavior, synchronized with Cython's compatibility check.

## 7. Result schemas and user interface

### 7.1 Named result tables

Reuse the existing owned addon-table mechanism.

| Proposed table | Contents |
|---|---|
| `wl_theta` | Bin index, lower edge, upper edge, representative angle |
| `wl_zeta` | Source IDs i,j,k, moment m, angular-bin indices a,b, signed annulus-averaged zeta_m |
| `wl_bm` | Optional projected bispectrum moments and their ell1,ell2 coordinates |
| `wl_background` | Optional distance, redshift, scale factor, normalized growth, and lensing efficiency |

The initial source IDs are all zero. Reserving those columns makes later
tomography straightforward. The canonical ordering should be source
combination, moment, first angular index, second angular index.

Metadata should record the scientific approximations, units, spectrum
reference redshift, source definition, binning, EFT convention, integration
settings, spectrum-domain policy, and input/code provenance.

For WL-only results:

- Absent standard C tables return `NULL` with zero rows.
- Python exposes absent standard tables as `None`.
- `result.z` retains its reference-redshift meaning.
- WL source information is available separately in metadata.

The wrapper must check availability before creating NumPy views; its current
[copying helper](../python/fkpt2.pyx) assumes nonempty arrays.

### 7.2 Proposed configuration names

| Purpose | Options |
|---|---|
| Route | `observables` |
| Physics | `wl_bispectrum`, `wl_alpha0`, `wl_ns` |
| Sources | `wl_source_type`, `wl_source_z`, `wl_source_file` |
| Harmonics | `wl_mmax`, `wl_Nell`, `wl_ellmin`, `wl_ellmax` |
| Projection | `wl_chi_min`, `wl_chi_panels`, `wl_chi_order`, `wl_Nphi` |
| Transform | FFTLog biases, taper width, binning choice |
| Diagnostics | `wl_write_bm`, `wl_write_background` |
| Spectrum domain | `wl_pk_extrapolation` and any explicit cutoff settings |

Numerical defaults should be selected from the convergence study. They should
not carry an implied precision guarantee.

## 8. Memory, threading, and dependencies

Each calculation should create a local `fkpt2_wl_context` containing immutable
inputs, prepared tables, and temporary arrays. The upstream gv, iv, and zv
globals should become context members. Gravity-specific `model_state` remains
reserved for the selected gravity model.

Radial integration should stream through distance nodes rather than retain a
complete distance-by-moment-by-angular-grid tensor. Principal bispectrum
storage then scales as

$$
O[(m_{\max}+1)N_\ell^2].
$$

Parallelize independent angular-grid entries first, with private scratch and
error buffers. Retain the existing cross-call solver serialization initially.
An addon callback must not recursively call `fkpt2_compute()`.

FFTW plan creation and destruction should occur serially. FFTW documents
special restrictions around concurrent planning; see its
[thread-safety documentation](https://www.fftw.org/fftw3_doc/Thread-safety.html).

Cleanup needs particular care because the
[workspace error path](../source/workspace.c) uses `longjmp`:

- Use tracked workspace allocation for ordinary temporary arrays.
- Keep FFTW resources inside explicit cleanup scopes.
- Avoid calls that can jump past those scopes while resources are live.
- Transfer or copy completed outputs into result-owned storage.

Add `WLON=0` as the default build setting. `WLON=1` enables FFTW3 discovery and
linking for both native and Python builds. Portable quadrature and
complex-gamma helpers can keep GSL optional for the initial port.

## 9. Validation strategy

Build validation around independent checks and identifiable reference
differences. Three classes of tests are needed:

| Test class | Examples |
|---|---|
| Mathematical checks | Equilateral tree bispectrum; cyclic symmetry; SPT amplitude scaling; EFT with zero coefficient reproduces SPT |
| Numerical checks | Independent background calculation; direct angular/radial quadrature; double-Hankel checks; grid and endpoint convergence |
| Integration checks | C/CLI/Python agreement; absent-table handling; repeated runs; failure cleanup; serial/OpenMP agreement; disabled-addon errors |

Additional essential tests are:

- Equivalent input spectra at z=0 and another `zout` produce the same WL prediction.
- Equivalent n_z and n_chi distributions give the same kernel and prediction.
- A narrow source distribution approaches the source-plane result.
- Odd multipoles retain the correct sign.
- Exchange symmetry holds for the single-source autocorrelation.
- Input-domain extension and decreasing the lower distance cutoff stabilize the requested angular range.

Upstream comparison fixtures should record the exact snapshot, source hashes,
input tables, normalization, numerical settings, and compiler information.

Two reference differences identified in the reviewed snapshot must be tracked
explicitly:

- The supplied emulator helper generates spectra at its configured nonzero
  redshift, while the C model interprets the table as a z=0 spectrum.
- The supplied C code uses `alphaEFT=-3`, while the reference proof specifies
  alpha0=+3.

Tests should distinguish reproduction of a particular snapshot from
convergence toward the stated equations.

A provisional numerical target could be

$$
|\Delta\zeta_m|
\leq 10^{-3}|\zeta_{m,\mathrm{ref}}|+10^{-6}S_m,
$$

where S_m is the maximum reference amplitude over the tested science range.
This is a proposed engineering target, to be assessed against independent
calculations. Actual observational precision requirements may demand tighter
settings.

## 10. Staged implementation and completion criteria

| Stage | Deliverable | Completion criterion |
|---|---|---|
| A. Scientific and interface baseline | Conventions, input contracts, output schemas, and reference fixtures | Baseline working tree and upstream snapshot identified; normalization and sign conventions specified |
| B. Execution and result support | Shared raw spectrum input, route selection, optional standard tables, metadata | Standard calculations retain their verified behavior; WL-only route safely reaches an addon without unrelated loop work |
| C. First usable WL calculation | Source plane, SPT bispectrum, projection, angular transform, C/CLI/Python access | Independent mathematical and numerical checks pass for a specified angular range |
| D. Complete initial physics | Primitive EFT, BiHalofit, tabulated source distributions | Each branch and source type passes its reference and convergence checks |
| E. Production integration | Metadata, packaging, documentation, OpenMP, cleanup testing | Optional builds and interfaces pass CI |
| F. Inference integration | Native-WL training vectors and direct-versus-emulated comparisons | Held-out errors satisfy the chosen science budget |
| G. Broader physics | Tomography, constant-w, then MG/neutrino treatments | Separate validation for each added physical model |

Stage F should reuse the existing
[3ptWL-compatible exporter](../python/fkpt2_emulator.py). It needs a WL
dataset-generation adapter and a stable vector/binning contract. Existing GSM
survey operators require separate WL counterparts.

The first usable milestone is Stage C. The complete initial WL addon is
Stages A-E, with documented numerical accuracy over a specified angular range
and input domain.

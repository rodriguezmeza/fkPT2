#!/usr/bin/env python3
"""Fit fixed-bias SymmetronFull and test shared EFT/shot values with fast/F6.

Reuses the saved full-loop comparison. Fits P0/P2 with five affine nuisance
parameters; the paper f(k)-IR prescription is primary and native f0-IR is a
control. Sharing is tested separately within each halo bin.
"""
import argparse
import copy
import csv
import hashlib
import importlib
import json
from pathlib import Path
import shutil
import sys
from types import SimpleNamespace

import numpy as np
from scipy.special import eval_legendre

PROJECT = Path(__file__).resolve().parents[1]
MODELS = ("F6", "Symmetron", "SymmetronFull")
REFERENCE = {"F6": "F6", "Symmetron": "Symmetron", "SymmetronFull": "Symmetron"}
GROUPS = {"full_fast": ("SymmetronFull", "Symmetron"),
          "full_F6": ("SymmetronFull", "F6"),
          "fast_F6": ("Symmetron", "F6"), "all_three": MODELS}
POLICIES = ("unrestricted", "nonnegative_power", "fixed_c4_control")
COLORS = {"F6": "#d55e00", "Symmetron": "#0072b2", "SymmetronFull": "#8c3ca0"}
LABELS = {"F6": "F6", "Symmetron": "Symmetron fast", "SymmetronFull": "SymmetronFull"}


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save_csv(path, rows):
    with path.open("w") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)


def angular_response(paper, result, fixed, constants, mu, rate):
    """Linear response in (c0,c2,c4,ctilde,Pshot), without loop terms."""
    names = paper.fkpt2.column_names("kfunctions")
    t = dict(zip(names, result.kfunctions.T)); nw = dict(zip(names, result.kfunctions_nw.T))
    k = t["k"][:, None]; mu = mu[None, :]; u = mu*mu
    f0 = result.f0; fk = t["fk"][:, None]
    f = fk if rate == "fk" else f0
    damping = (1+u*f*(2+f))*constants["Sigma2"]+u*f*f*(u-1)*constants["deltaSigma2"]
    exp = np.exp(-k*k*damping)
    mixed = exp*t["pklinear"][:, None]+(1-exp)*nw["pklinear"][:, None]
    eft = k*k*mixed
    basis = [eft*eval_legendre(ell, mu) for ell in (0, 2, 4)]
    basis += [(mu*k*f0)**4*constants["sigma2v"]**2*(fixed["b1"]+u*fk)**2*mixed,
              np.ones_like(mixed)]
    return np.stack(basis, axis=-1)


def make_case(fitlib, paper, seed, rows, rate, lower, upper, samples):
    """Native f0 affine response plus an independently assembled IR change."""
    c = dict(seed)
    result, fixed, constants = c["result"], c["fixed"], c["constants"]
    response_result = c.get("response_result", result)
    base, basis = c["base"].copy(), c["basis"].copy()
    if rate == "fk":
        f0, _ = paper.reconstruct(result, fixed, constants=constants)
        fk, _ = paper.reconstruct(result, fixed, constants=constants, rate="fk")
        base[:, 1:] += fk[:, 1:]-f0[:, 1:]
        mu, weights = np.polynomial.legendre.leggauss(16)
        delta = angular_response(paper, response_result, fixed, constants, mu, "fk")-angular_response(paper, response_result, fixed, constants, mu, "f0")
        for i, ell in enumerate((0, 2, 4)):
            basis[:, i, :] += np.sum(delta*(weights*eval_legendre(ell, mu))[None, :, None], axis=1)*(2*ell+1)/2
    # Exact isotropic shot convention; remove roundoff from differencing C runs.
    np.testing.assert_allclose(basis[:, :, 4], np.tile([1., 0., 0.], (len(base), 1)), atol=5e-10)
    basis[:, :, 4] = [1., 0., 0.]
    blocks, zero, target, errors, layout = [], [], [], [], []
    for ell, col in ((0, 0), (2, 1)):
        x, y = paper.reference_curve(rows, c["halo"], REFERENCE[c["model"]], ell)
        q = np.linspace(max(lower, x[0]), min(upper, x[-1]), samples)
        error = float(np.median([float(r["kP_pixel_error"]) for r in rows
            if r["halo"] == c["halo"] and r["model"] == REFERENCE[c["model"]] and int(r["ell"]) == ell]))
        obs = np.interp(q, x, y)
        blocks.append(q[:, None]*fitlib.interpolate(base[:, 0], basis[:, col, :], q))
        zero.append(q*fitlib.interpolate(base[:, 0], base[:, col+1], q))
        target.append(obs); errors.append(np.full(len(q), error))
        layout.append(dict(ell=ell, k=q, reference=obs, pixel_error=error))
    q, mu = np.linspace(lower, upper, 129), np.linspace(0., 1., 129)
    angular, _ = paper.reconstruct(result, fixed, constants=constants, angular_mu=mu, rate=rate)
    response = angular_response(paper, response_result, fixed, constants, mu, rate)
    c.update(base=base, basis=basis, rate=rate, A=np.vstack(blocks), zero=np.concatenate(zero),
        y=np.concatenate(target), error=np.concatenate(errors), layout=layout,
        angular_k=q, mu=mu, angular_zero=fitlib.interpolate(base[:, 0], angular[:, 1:], q),
        angular_A=fitlib.interpolate(base[:, 0], response, q),
        angular_norm=fitlib.interpolate(base[:, 0], base[:, 1], q)[:, None])
    return c


def members(name):
    return (name[len("separate_"):],) if name.startswith("separate_") else GROUPS[name]


def attach_metrics(fitlib, cases, fit, lower, upper):
    fit["metrics"] = {}
    fit["minimax_fractional_fit"]["metrics"] = {}
    for c in cases:
        _, fit["metrics"][c["model"]] = fitlib.evaluate(c, fit, lower, upper)
        _, fit["minimax_fractional_fit"]["metrics"][c["model"]] = fitlib.evaluate(c, fit["minimax_fractional_fit"], lower, upper)


def validate_native(fitlib, paper, case, theta, k, pk, lower, upper):
    """Rerun a sparse subset of the original k grid with the fitted values."""
    n = len(case["base"])
    assert (n-1) % 20 == 0
    step = (n-1)//20
    pars = {**fitlib.native_parameters(case, theta), "Nk": 21}
    native = paper.fkpt2.compute(k, pk, parameters=pars)
    expected = case["base"].copy(); expected[:, 1:] += case["basis"]@theta
    expected = expected[::step]
    np.testing.assert_allclose(native.multipoles[:, 0], expected[:, 0], rtol=2e-14, atol=0)
    np.testing.assert_allclose(native.linear, case["result"].linear, rtol=3e-12, atol=1e-10)
    reference_loops = case["result"].kfunctions[::step]
    scale = np.maximum(np.abs(reference_loops[:, 27:28]), 1.)
    loop_error = float(np.max(np.abs(native.kfunctions[:, 1:]-reference_loops[:, 1:])/scale))
    assert loop_error < 3e-8, loop_error
    actual = native.multipoles.copy()
    if case["rate"] == "fk":
        f0, _ = paper.reconstruct(native, pars, constants=case["constants"])
        fk, _ = paper.reconstruct(native, pars, constants=case["constants"], rate="fk")
        actual[:, 1:] += fk[:, 1:]-f0[:, 1:]
    norm = np.abs(case["base"][::step, 1:2])
    error = float(np.max(np.abs(actual[:, 1:]-expected[:, 1:])/norm))
    assert error < 3e-7, (case["halo"], case["model"], error)
    return dict(max_error_relative_to_zero_nuisance_P0=error,
        max_loop_error_relative_to_PL=loop_error, Nk=21,
        unchanged_linear_growth=True, unchanged_loop_kernels=True)


def plot_results(fitlib, paper, cases, fits, out, lower, upper):
    plt = paper.plt
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "svg.fonttype": "none"})
    names = {"unrestricted": "All five coefficients free",
             "nonnegative_power": "All five free, with nonnegative angular power",
             "fixed_c4_control": "Control: α4 fixed, other four coefficients fitted"}
    for policy in POLICIES:
        fig, axes = plt.subplots(2, 2, figsize=(12, 7.8), sharex=True)
        fig.subplots_adjust(left=.085, right=.98, bottom=.13, top=.79, hspace=.27, wspace=.24)
        fig.suptitle("EFT and shot-noise fits: full Symmetron, fast Symmetron and F6",
                     x=.085, y=.97, ha="left", fontsize=15, weight="bold")
        fig.text(.085, .92, f"Ωm = 0.30, z = 0.5 | biases and gravity fixed | {lower:.2f} ≤ k ≤ {upper:.2f} h/Mpc | f(k)-IR", fontsize=10)
        fig.text(.085, .875, names[policy]+". Solid: separate fits; dashed: one vector shared by all three.", fontsize=9)
        for j, halo in enumerate(cases):
            for i, ell in enumerate((0, 2)):
                ax = axes[i, j]
                for model in MODELS:
                    c = cases[halo][model]; item = c["layout"][i]; q = item["k"]
                    for group, style in (("separate_"+model, "-"), ("all_three", "--")):
                        table, _ = fitlib.evaluate(c, fits[policy][halo][group], lower, upper)
                        pred = q*fitlib.interpolate(table[:, 0], table[:, i+1], q)
                        ax.plot(q, 100*(pred/item["reference"]-1), color=COLORS[model], ls=style,
                                lw=1.8, label=LABELS[model] if style == "-" else None)
                ax.axhline(0, color="gray", lw=.8); ax.grid(alpha=.2); ax.set_xlim(lower, upper)
                ax.set_title(f"{halo.capitalize()} · $P_{ell}$")
                ax.set_ylabel("(fit / paper − 1) [%]")
                if i == 1: ax.set_xlabel(r"$k\ [h\,\mathrm{Mpc}^{-1}]$")
        fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="upper center", bbox_to_anchor=(.54, .85), ncol=3, frameon=False)
        fig.text(.085, .036, "Full and fast Symmetron use the same digitized Symmetron reference. Weights are raster-reading errors, not a covariance.", fontsize=8.5)
        fig.text(.085, .014, "Reference: Morales-Navarrete & Cervantes-Cota, arXiv:2506.09304v3, Fig. 6 (CC BY 4.0).", fontsize=8)
        paper.save(fig, out, f"{policy}_fit_residuals")

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 5.0), sharey=True)
    fig.subplots_adjust(left=.08, right=.98, bottom=.22, top=.79, wspace=.15)
    fig.suptitle("Best achievable worst P0/P2 error with fixed biases", x=.08, y=.97,
                 ha="left", fontsize=16, weight="bold")
    fig.text(.08, .91, "Global minimax fits over the sampled curves | all five coefficients free; constant Pshot ≥ 0", fontsize=10)
    order = ("separate_F6", "separate_Symmetron", "separate_SymmetronFull", "fast_F6", "full_fast", "full_F6", "all_three")
    labels = ("F6", "Fast", "Full", "Fast + F6", "Full + fast", "Full + F6", "All three")
    for ax, halo in zip(axes, cases):
        vals = [fits["unrestricted"][halo][name]["minimax_fractional_fit"]["minimum_maximum_error_percent"] for name in order]
        colors = [COLORS["F6"], COLORS["Symmetron"], COLORS["SymmetronFull"], "#8c939e", "#8c939e", "#8c939e", "#313b48"]
        bars = ax.bar(np.arange(len(vals)), vals, color=colors, width=.72)
        ax.bar_label(bars, fmt="%.2f", padding=3, fontsize=9)
        ax.set_xticks(np.arange(len(vals)), labels, rotation=35, ha="right")
        ax.set_title(halo.capitalize()); ax.set_ylim(0, max(vals)*1.17); ax.grid(axis="y", alpha=.2)
        ax.axhline(1, color="gray", ls=":", lw=1)
    axes[0].set_ylabel("Minimum worst fractional residual [%]")
    fig.text(.08, .025, "A deterministic curve-matching bound, not a confidence level or statistical rejection of shared nuisance values.", fontsize=9)
    paper.save(fig, out, "sharing_minimax")


def report(data, out, fitlib):
    lines = ["SymmetronFull EFT / constant shot-noise fits and sharing test", "="*63, "",
        "Omega_m=.30, z=.5; identical fixed F6-table biases within each halo bin.",
        "Full/fast Symmetron: beta0=1, m0=1 h/Mpc, a_ssb=.5, screening=1.",
        "F6: existing HS addon with |fR0|=1e-6. CLASS normalization is unchanged.",
        "Fitted: alpha0, alpha2, alpha4 [(Mpc/h)^2], ctilde [dimensionless],",
        "constant Pshot [(Mpc/h)^3]. Pshot>=0; alpha0shot=1, alpha2shot=0.",
        "ctilde retains native sigma_v^4. No cosmology, bias or gravity is fitted.",
        f"Fit range: {data['fit_range']} h/Mpc, {data['samples_per_multipole']} samples per multipole.",
        "Primary IR: paper f(k); native f0-IR is separately refitted as a control.", "",
        "Full and fast Symmetron have identical linear spectra, growth and bias,",
        "so their EFT/shot response templates are identical. Their full-minus-fast",
        "multipole difference is independent of any SHARED nuisance vector.",
        "Full zero-nuisance power is recovered from saved full/fast native tables",
        "and a native fast zero-nuisance calculation. Sparse full native reruns",
        "validate the transfer and representative fitted and minimax vectors.", "",
        "Reference: digitized Fig.6 of arXiv:2506.09304v3, not numerical data from",
        "the authors. Fig.6 contains FAST Symmetron. Both Symmetron calculations",
        "are fitted to that SAME target; this is not an independent Full dataset.",
        "Raster points are correlated. No covariance or statistical likelihood is",
        "available; weighted sums are descriptive and give no p-values or confidence intervals.",
        "The paper quotes Omega_m=.281. The requested Omega_m=.30 diagnostic",
        "and fixed biases are retained, rather than inferred as the authors' inputs.", "",
        "Policies: unrestricted = all five free, Pshot>=0; nonnegative_power also",
        "requires P(k,mu)>=0 on a 129x129 grid in the fitted range. This is a grid",
        "consistency condition, not a guarantee of physical EFT coefficients.",
        "fixed_c4_control additionally holds Legendre c4 (equivalently alpha4) at",
        "its pre-fit F6-table value. P4 has no reference here, leaving a weak c4",
        "direction. Large, cancelling coefficients must not be read as measurements.", ""]
    for halo in data["fixed_biases"]:
        lines.append(halo+" fixed biases: "+json.dumps(data["fixed_biases"][halo]))
    fits = data["fits"]["fk"]
    for policy in POLICIES:
        lines += ["", policy, "-"*len(policy),
            "halo    fit                         model            RMS P0[%] RMS P2[%] max |P2|[%] worst minimax[%]"]
        for halo, groups in fits[policy].items():
            for name, fit in groups.items():
                for model, m in fit["metrics"].items():
                    lines.append(f"{halo:7} {name:27} {model:16} {m['P0']['rms_percent']:9.3f} {m['P2']['rms_percent']:9.3f} {m['P2']['max_absolute_percent']:11.3f} {fit['minimax_fractional_fit']['minimum_maximum_error_percent']:16.3f}")
            lines += ["", f"{halo} native fitted coefficients: alpha0 alpha2 alpha4 ctilde Pshot"]
            for name, fit in groups.items():
                lines.append(f"{name:27} "+" ".join(f"{fit['native_parameters'][n]:15.7g}" for n in fitlib.ANGULAR_NAMES))
    lines += ["", "Sharing assessment (all five free)", "-"*35]
    for halo in data["fixed_biases"]:
        groups = fits["nonnegative_power"][halo]
        sep = groups["separate_SymmetronFull"]["metrics"]["SymmetronFull"]
        joint = groups["all_three"]["metrics"]["SymmetronFull"]
        floor = fits["unrestricted"][halo]["all_three"]["minimax_fractional_fit"]["minimum_maximum_error_percent"]
        lines.append(f"{halo}: Full P2 RMS separate={sep['P2']['rms_percent']:.3f}%, shared-all={joint['P2']['rms_percent']:.3f}%; unrestricted shared-all minimax floor={floor:.3f}%.")
    lines += ["A shared nuisance vector is assessed by its prediction error and penalty",
        "relative to separate fits, not by comparing poorly identified coefficients.",
        "Minimax floors are global LP bounds for the specified sampled curves and",
        "affine nuisance family. They do not statistically exclude a gravity model.",
        "A constant shot term changes P0 only. Fixed linear bias and growth limit",
        "how well k^2 P_L and k^4 P_Kaiser counterterms can repair the P2 shape.", "",
        "Validation and controls", "-"*23,
        f"Largest sparse native validation error / zero-nuisance P0: {data['validation_summary']['max_native_error_relative_to_P0']:.3e}.",
        f"Largest fitted-growth change: {data['validation_summary']['max_growth_change']:.3e}.",
        "Synthetic recovery tests the affine least-squares basis. Full native",
        "reruns cover zero nuisance, each primary pair/triple fit, separate Full",
        "fits under all policies, and the primary all-three minimax vector.",
        "Native f0-IR refits, previous shared-vector transfer and sample-density",
        "checks are recorded in fit_results.json. No parameter uncertainties are assigned.", "",
        "Outputs: fitted_parameters.csv; curves.csv; per-fit P0/P2/P4 tables;",
        "nonnegative_power_fit_residuals.png; sharing_minimax.png; all policies",
        "as PNG/SVG; input/provenance hashes and full results in fit_results.json.", "",
        "Run: python3 examples/fit_symmetron_full_paper.py --threads 4"]
    (out/"fit_report.txt").write_text("\n".join(lines)+"\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-directory", type=Path, default=PROJECT/"Output_SymmetronFull_vs_fast_Om030_z05")
    parser.add_argument("--output", type=Path, default=PROJECT/"Output_SymmetronFull_EFT_fits_Om030_z05")
    parser.add_argument("--backend-path", type=Path)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--kmin-fit", type=float, default=.04)
    parser.add_argument("--kmax-fit", type=float, default=.17)
    parser.add_argument("--samples", type=int, default=65)
    parser.add_argument("--skip-native-validation", action="store_true")
    args = parser.parse_args()
    source_dir, out = args.input_directory.resolve(), args.output.resolve()
    if out == source_dir or out in source_dir.parents or source_dir in out.parents:
        parser.error("Use separate, non-nested input and output directories")
    if not .005 <= args.kmin_fit < args.kmax_fit <= .27 or args.samples < 6 or args.threads < 1:
        parser.error("Require fit range within [.005,.27], at least 6 samples and positive threads")
    sys.path.insert(0, str(args.backend_path.resolve() if args.backend_path else PROJECT/"python"))
    fkpt2 = importlib.import_module("fkpt2")
    paper = importlib.import_module("reproduce_symmetron_paper")
    fitlib = importlib.import_module("fit_symmetron_paper")
    metadata_path = source_dir/"comparison.json"
    record = json.loads(metadata_path.read_text()); source = Path(record["input"])
    assert record["cosmology"]["Om"] == .30
    assert digest(source) == record["input_sha256"]
    assert digest(record["digitization"]["pdf"]) == record["digitization"]["pdf_sha256"]
    out.mkdir(parents=True, exist_ok=True); (out/"published").mkdir(exist_ok=True)
    for name in ("figure6_absolute.csv", "digitization.json"):
        shutil.copy2(source_dir/"published"/name, out/"published"/name)
    rows = paper.read_rows(out/"published/figure6_absolute.csv")
    k, pk = np.loadtxt(source, unpack=True)
    native_record = copy.deepcopy(record)
    native_record["common_parameters"]["numberThreads"] = args.threads
    for halo in native_record["results"]:
        for meta in native_record["results"][halo].values(): meta["parameters"]["numberThreads"] = args.threads
    data = dict(cosmology=record["cosmology"], gravity={m: record["gravity"][m] for m in MODELS},
        input=str(source), input_sha256=digest(source), source_directory=str(source_dir),
        source_metadata_sha256=digest(metadata_path), backend=str(Path(fkpt2.__file__).resolve()),
        backend_sha256=digest(fkpt2.__file__), fit_range=[args.kmin_fit, args.kmax_fit],
        samples_per_multipole=args.samples, primary_IR="fk", groups=GROUPS,
        reference_model=REFERENCE, fixed_biases={}, fits={rate: {p: {} for p in POLICIES} for rate in ("fk", "f0")},
        source_sha256={str(p): digest(PROJECT/p) for p in (Path("examples/fit_symmetron_full_paper.py"),
            Path("examples/fit_symmetron_paper.py"), Path("examples/reproduce_symmetron_paper.py"), Path("source/rsd.c"))},
        validation_summary=dict(max_native_error_relative_to_P0=0., max_growth_change=0.),
        template_checks={}, previous_shared_transfer={}, sample_density_checks={})
    cases = {rate: {} for rate in ("fk", "f0")}
    param_rows, curve_rows = [], []
    for halo in ("halos1", "halos2"):
        print("Building response templates:", halo, flush=True)
        seeds = {m: fitlib.build_case(source, native_record, halo, m, rows, args.kmin_fit, args.kmax_fit, args.samples)
                 for m in ("F6", "Symmetron")}
        fullmeta = native_record["results"][halo]["SymmetronFull"]
        result = SimpleNamespace(**{field: np.loadtxt(source_dir/halo/"SymmetronFull"/f"{field}.txt")
            for field in ("linear", "kfunctions", "kfunctions_nw")},
            multipoles=np.loadtxt(source_dir/halo/"SymmetronFull/multipoles_native_f0_IR.txt"),
            f0=fullmeta["f0"], sigma8=fullmeta["sigma8_z05"])
        fast = seeds["Symmetron"]
        fast_prior = np.loadtxt(source_dir/halo/"Symmetron/multipoles_native_f0_IR.txt")
        np.testing.assert_allclose(result.linear, fast["result"].linear, rtol=2e-14, atol=1e-12)
        assert fullmeta["constants"] == fast["constants"] and result.f0 == fast["result"].f0
        fullbase = fast["base"].copy()
        fullbase[:, 1:] += result.multipoles[:, 1:]-fast_prior[:, 1:]
        fullfixed = {**fast["fixed"], **record["gravity"]["SymmetronFull"]}
        seeds["SymmetronFull"] = {**fast, "model": "SymmetronFull", "result": result,
                                  "response_result": fast["result"],
                                  "fixed": fullfixed, "base": fullbase}
        data["fixed_biases"][halo] = {n: fullfixed[n] for n in ("b1", "b2", "bs2", "b3nl")}
        for m in MODELS:
            assert all(seeds[m]["fixed"][n] == v for n, v in data["fixed_biases"][halo].items())
        for rate in cases:
            cases[rate][halo] = {m: make_case(fitlib, paper, seeds[m], rows, rate,
                args.kmin_fit, args.kmax_fit, args.samples) for m in MODELS}
            np.testing.assert_array_equal(cases[rate][halo]["Symmetron"]["basis"], cases[rate][halo]["SymmetronFull"]["basis"])
            for policy in POLICIES:
                data["fits"][rate][policy][halo] = {}
                positive = policy != "unrestricted"
                fixed_c4 = fast["reference_c4"] if policy == "fixed_c4_control" else None
                groups = {**{"separate_"+m: (m,) for m in MODELS}, **GROUPS}
                for name, names in groups.items():
                    group = [cases[rate][halo][m] for m in names]
                    fit = fitlib.solve(group, positive, fixed_c4)
                    attach_metrics(fitlib, group, fit, args.kmin_fit, args.kmax_fit)
                    data["fits"][rate][policy][halo][name] = fit
                    param_rows.append(dict(IR=rate, policy=policy, halo=halo, fit=name, **fit["native_parameters"]))
                    folder = out/rate/policy/halo/name; folder.mkdir(parents=True, exist_ok=True)
                    for c in group:
                        table, _ = fitlib.evaluate(c, fit, args.kmin_fit, args.kmax_fit)
                        np.savetxt(folder/f"{c['model']}_multipoles.txt", table, fmt="%.15e", header="k P0 P2 P4")
                        mm_table, _ = fitlib.evaluate(c, fit["minimax_fractional_fit"], args.kmin_fit, args.kmax_fit)
                        np.savetxt(folder/f"{c['model']}_minimax_multipoles.txt", mm_table, fmt="%.15e", header="k P0 P2 P4")
                        if rate == "fk":
                            for item in c["layout"]:
                                pred = item["k"]*fitlib.interpolate(table[:, 0], table[:, 1 if item["ell"] == 0 else 2], item["k"])
                                curve_rows.extend(dict(policy=policy, halo=halo, fit=name, model=c["model"],
                                    reference_model=REFERENCE[c["model"]], ell=item["ell"], k=float(q), paper_kP=float(y),
                                    fit_kP=float(p), residual_percent=float(100*(p/y-1)))
                                    for q, y, p in zip(item["k"], item["reference"], pred))
                    print(rate, policy, halo, name, "minimax [%]", round(fit["minimax_fractional_fit"]["minimum_maximum_error_percent"], 4), flush=True)
        # Recover arbitrary synthetic parameters in the old solver, and verify
        # shared Full-fast offsets are unchanged by a nonzero common vector.
        a, b = (cases["fk"][halo][m] for m in ("SymmetronFull", "Symmetron"))
        theta = np.array([2., -3., 1., .1, 800.])
        diff0 = a["base"][:, 1:]-b["base"][:, 1:]
        diff1 = (a["base"][:, 1:]+a["basis"]@theta)-(b["base"][:, 1:]+b["basis"]@theta)
        np.testing.assert_allclose(diff1, diff0, rtol=2e-10, atol=2e-10)
        data["template_checks"][halo] = dict(identical_full_fast_response=True,
            full_fast_shared_offset_invariant=True,
            source_linear_sha256=digest(source_dir/halo/"SymmetronFull/linear.txt"))
        # A denser sampling changes the fit objective, not the native spectra.
        fine = {m: make_case(fitlib, paper, seeds[m], rows, "fk", args.kmin_fit, args.kmax_fit, 129) for m in MODELS}
        data["sample_density_checks"][halo] = {}
        for name in ("separate_SymmetronFull", "all_three"):
            group = [fine[m] for m in members(name)]
            fitted = fitlib.solve(group, positive=True)
            attach_metrics(fitlib, group, fitted, args.kmin_fit, args.kmax_fit)
            data["sample_density_checks"][halo][name] = fitted
        previous = PROJECT/"Output_Symmetron_EFT_fits_Om030_z05/fit_results.json"
        if previous.exists():
            old = json.loads(previous.read_text())["fits"]["nonnegative_power"][halo]["shared"]
            theta = np.array(old["theta"])
            transfer = dict(theta=theta, metrics={})
            for m in MODELS:
                _, transfer["metrics"][m] = fitlib.evaluate(cases["fk"][halo][m], transfer, args.kmin_fit, args.kmax_fit)
            data["previous_shared_transfer"][halo] = transfer
        if not args.skip_native_validation:
            for policy in POLICIES:
                groups = data["fits"]["fk"][policy][halo]
                for name, fit in groups.items():
                    names = members(name)
                    validate = [m for m in names if m != "SymmetronFull" or policy == "nonnegative_power" or name == "separate_SymmetronFull"]
                    for m in validate:
                        value = validate_native(fitlib, paper, cases["fk"][halo][m], fit["theta"], k, pk, args.kmin_fit, args.kmax_fit)
                        fit.setdefault("native_validation", {})[m] = value
                        data["validation_summary"]["max_native_error_relative_to_P0"] = max(data["validation_summary"]["max_native_error_relative_to_P0"], value["max_error_relative_to_zero_nuisance_P0"])
                if policy == "nonnegative_power":
                    full = cases["fk"][halo]["SymmetronFull"]
                    check = validate_native(fitlib, paper, full, np.zeros(5), k, pk, args.kmin_fit, args.kmax_fit)
                    data["template_checks"][halo]["full_zero_native_validation"] = check
                    check = validate_native(fitlib, paper, full, groups["all_three"]["minimax_fractional_fit"]["theta"], k, pk, args.kmin_fit, args.kmax_fit)
                    groups["all_three"]["minimax_fractional_fit"]["native_validation"] = check
            print("Native sparse validation passed:", halo, flush=True)
        (out/"fit_checkpoint.json").write_text(json.dumps(fitlib.serializable(data), indent=2)+"\n")
    plot_results(fitlib, paper, cases["fk"], data["fits"]["fk"], out, args.kmin_fit, args.kmax_fit)
    data = fitlib.serializable(data)
    (out/"fit_results.json").write_text(json.dumps(data, indent=2)+"\n")
    save_csv(out/"fitted_parameters.csv", param_rows); save_csv(out/"curves.csv", curve_rows)
    report(data, out, fitlib)
    assert digest(metadata_path) == data["source_metadata_sha256"]
    print("Saved fits and sharing tests in", out, flush=True)


if __name__ == "__main__":
    main()

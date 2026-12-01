#!/usr/bin/env python3
"""Signed-constant free-bias fits for full/fast Symmetron and F6.

The signed additive constant is unbounded in both directions. Biases are
independent per model, co-evolution is imposed, and only the five EFT/shot
coefficients are shared within each halo bin. Gravity is never fitted.
"""
import argparse
import importlib
import json
from pathlib import Path
import shutil
import sys

import numpy as np
from scipy.optimize import least_squares

PROJECT = Path(__file__).resolve().parents[1]
POLICIES = ("unrestricted_signed", "nonnegative_power_signed")


def plot_results(core, paper, data, cases, models, out):
    plt = paper.plt
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "svg.fonttype": "none"})
    for policy in POLICIES:
        fig, axes = plt.subplots(2, 2, figsize=(12, 7.8), sharex=True)
        fig.subplots_adjust(left=.085, right=.98, bottom=.13, top=.79, hspace=.28, wspace=.24)
        fig.suptitle("Signed-constant refits: Full Symmetron, fast Symmetron and F6",
                     x=.085, y=.97, ha="left", fontsize=16, weight="bold")
        fig.text(.085, .92, f"z = 0.5, Ωm = {data['cosmology']['Om']:g} | free b₁,b₂; co-evolution | fixed gravity | 0.04 ≤ k ≤ 0.17 h/Mpc", fontsize=10)
        ir = data.get("ir_settings", {})
        fig.text(.085, .895, f"BAO scale = {ir.get('bao',104):g} Mpc/h; IR cutoff = {ir.get('ir_cutoff',.4):g} h/Mpc; compensation = {ir.get('ir_compensation','kaiser')}", fontsize=8.5)
        check = "; nonnegative total angular power" if policy == "nonnegative_power_signed" else "; angular power unrestricted"
        fig.text(.085, .875, "Signed constant, f(k)-IR"+check+". Solid: separate fits; dashed: shared EFT/shot vector.", fontsize=9)
        for j, halo in enumerate(("halos1", "halos2")):
            fits = data["fits"][policy][halo]
            for i, ell in enumerate((0, 2)):
                ax = axes[i, j]
                for model in core.MODELS:
                    for name, ls in (("separate_"+model, "-"), ("all_three", "--")):
                        fit = fits[name]; b = fit["metrics"][model]["biases"]
                        table = core.spectrum(models[model], b["b1"], b["b2"], np.asarray(fit["theta"]))
                        item = cases[halo][model]["layout"][i]; q = item["k"]
                        pred = q*np.interp(q, table[:, 0], table[:, i+1])
                        ax.plot(q, 100*(pred/item["reference"]-1), color=core.COLORS[model], ls=ls,
                                lw=1.8, label=core.LABELS[model] if ls == "-" else None)
                ax.axhline(0, color="gray", lw=.8); ax.grid(alpha=.2); ax.set_xlim(.04, .17)
                ax.set_title(f"{halo.capitalize()} · $P_{ell}$"); ax.set_ylabel("(fit / paper − 1) [%]")
                if i == 1: ax.set_xlabel(r"$k\ [h\,\mathrm{Mpc}^{-1}]$")
        fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="upper center", bbox_to_anchor=(.53, .85), ncol=3, frameon=False)
        fig.text(.085, .035, "Biases remain independent in shared fits. Both Symmetron versions target the same published fast-Symmetron curve.", fontsize=8.5)
        fig.text(.085, .014, "Reference: arXiv:2506.09304v3, Fig. 6 (CC BY 4.0); correlated raster estimates, not an observational covariance.", fontsize=8.3)
        paper.save(fig, out, "signed_shot_residuals" if policy == "nonnegative_power_signed" else "unrestricted_signed_residuals")
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 5.0), sharey=True)
    fig.subplots_adjust(left=.08, right=.98, bottom=.22, top=.79, wspace=.15)
    fig.suptitle("Nuisance sharing with signed constant shot offsets", x=.08, y=.97,
                 ha="left", fontsize=16, weight="bold")
    fig.text(.08, .91, f"Ωm = {data['cosmology']['Om']:g} | Best-found worst P0/P2 errors | free model-specific biases | nonnegative total angular power", fontsize=9.5)
    order = ("separate_F6", "separate_Symmetron", "separate_SymmetronFull", "fast_F6", "full_fast", "full_F6", "all_three")
    labels = ("F6", "Fast", "Full", "Fast + F6", "Full + fast", "Full + F6", "All three")
    for ax, halo in zip(axes, ("halos1", "halos2")):
        vals = [data["fits"]["nonnegative_power_signed"][halo][name]["minimax"]["best_found_worst_percent"] for name in order]
        colors = [core.COLORS["F6"], core.COLORS["Symmetron"], core.COLORS["SymmetronFull"], "#8c939e", "#8c939e", "#8c939e", "#313b48"]
        bars = ax.bar(np.arange(len(vals)), vals, color=colors, width=.72); ax.bar_label(bars, fmt="%.2f", padding=3, fontsize=9)
        ax.set_xticks(np.arange(len(vals)), labels, rotation=35, ha="right"); ax.set_title(halo.capitalize())
        ax.set_ylim(0, max(vals)*1.18); ax.grid(axis="y", alpha=.2); ax.axhline(1., color="gray", ls=":", lw=1.)
    axes[0].set_ylabel("Best-found worst fractional residual [%]")
    fig.text(.08, .025, "Nonlinear multistart search: these are best-found errors, not proven global lower bounds or statistical significance levels.", fontsize=8.5)
    paper.save(fig, out, "signed_shot_sharing")


def report(core, data, out):
    c = data["cosmology"]
    lines = [f"Signed constant shot-noise fits with free biases at Omega_m={c['Om']:g}", "="*66, "",
        f"z=.5; Omega_m={c['Om']:g}, Omega_b={c['Omega_b']:g}, h={c['h']:g}, ns={c['n_s']:g}, sigma8(z=0)={c['sigma8_today']:g}.",
        "Gravity fixed: Symmetron beta0=1, m0=1 h/Mpc, a_ssb=.5, screening=1;",
        "F6 uses the existing HS addon with |fR0|=1e-6. No gravity, cosmology,",
        "linear growth or spectrum normalization is fitted.",
        "Every model has its own free b1,b2, even in pair/triple shared-EFT fits.",
        "At every trial: bs2=-4(b1-1)/7; b3nl=32(b1-1)/315.",
        "The signed constant Pshot is UNBOUNDED in both directions; alpha0shot=1,",
        "alpha2shot=0. It is an additive offset for a possibly shot-subtracted",
        "spectrum, rather than a nonnegative Poisson-noise measurement.",
        "Shared within a halo bin: alpha0,alpha2,alpha4,ctilde,Pshot. No sharing",
        "between halo bins. alpha_i units=(Mpc/h)^2; Pshot=(Mpc/h)^3; ctilde",
        "is dimensionless and retains the native sigma_v^4 factor.",
        "Fit P0/P2 on .04<=k<=.17 h/Mpc, 65 uniform samples per multipole,",
        "with the paper f(k)-IR prescription. P4 is not constrained by a reference.", "",
        "unrestricted_signed fits impose only positive b1 (numerical floor 1e-6).",
        "nonnegative_power_signed additionally checks total P(k,mu)>=0 on a",
        "refined 129x129 grid; it places NO sign bound on the constant offset.",
        "Counterterms and b2 have no bounds. Search starting ranges are not priors.",
        "The b1-dependent NLO response and all co-evolution terms update during",
        "fitting. Exact quadratic bias templates are independently checked with",
        "native reruns, including the Full model at fitted parameter vectors.", "",
        "Reference: supplied arXiv:2506.09304v3 Fig.6 (CC BY 4.0). These are",
        "digitized raster curves, not numerical data from the authors. Full and",
        "fast use the SAME published fast-Symmetron target. The paper quotes",
        "Omega_m=.281. Pixel weights are not",
        "an observational covariance; no confidence intervals or p-values follow.",
        "Free-bias optimization is nonlinear. Minimax errors below are BEST FOUND",
        "by multistart local searches with conditional linear optimization, not",
        "proven global lower bounds or statistical exclusions of shared values.", ""]
    for policy, halos in data["fits"].items():
        lines += ["", policy, "-"*len(policy),
            "halo    group                    model             b1        b2       RMS P0[%] RMS P2[%] max |P2|[%]"]
        for halo, groups in halos.items():
            for name, fit in groups.items():
                for model, m in fit["metrics"].items():
                    b = m["biases"]
                    lines.append(f"{halo:7} {name:24} {model:16} {b['b1']:9.5f} {b['b2']:9.5f} {m['P0']['rms_percent']:10.3f} {m['P2']['rms_percent']:10.3f} {m['P2']['max_absolute_percent']:11.3f}")
            lines += ["", halo+": alpha0 alpha2 alpha4 ctilde Pshot"]
            for name, fit in groups.items():
                lines.append(f"{name:24} "+" ".join(f"{fit['nuisance'][n]:15.7g}" for n in core.NAMES))
                if "minimax" in fit:
                    lines.append(f"  best-found worst residual={fit['minimax']['best_found_worst_percent']:.5f}%")
    lines += ["", "Sharing assessment (total-angular-power consistency control)", "-"*60]
    for halo, groups in data["fits"]["nonnegative_power_signed"].items():
        for name in core.GROUPS:
            fit = groups[name]
            lines.append(f"{halo} {name}: weighted-square penalty versus separate fits={fit['sharing_penalty_percent']:.3f}%; best-found worst residual={fit['minimax']['best_found_worst_percent']:.3f}%.")
    lines += ["", "Checks", "-"*6,
        f"Native sparse reruns: {len(data['native_validation'])}; max multipole error / PL={max(v['max_multipole_error_relative_to_PL'] for v in data['native_validation'].values()):.3e}.",
        f"Max native linear growth change={max(v['max_growth_relative_change'] for v in data['native_validation'].values()):.3e}.",
        f"Max analytic-Jacobian finite-difference discrepancy={max(data['derivative_checks'].values()):.3e}.",
        "Both original halo catalogues and all three model references are fitted.",
        "Dense (401-point) residual checks are saved in fit_results.json.",
        "Earlier signed-control regression and nonnegative-shot containment checks",
        "are applied only when the baseline cosmology AND input spectrum match.",
        "The original runs and the nonnegative-shot baseline have not been changed.", "",
        "Interpretation: judge sharing by prediction errors and their penalty",
        "relative to separate fits. Large cancelling coefficients and weak alpha4",
        "identification without P4 are not physical parameter measurements.", "",
        "Outputs: primary_parameters.csv (separate and all-three solutions),",
        "fitted_parameters.csv (all pair/triple fits), nuisance_vectors.csv,",
        "curves.csv, fit_results.json, signed_shot_residuals.png/.svg,",
        "signed_shot_sharing.png/.svg and per-fit multipole tables.", "",
        "Run: python3 examples/refit_symmetron_signed_shot.py --threads 4",
        "For another cosmology, specify --input-directory and a new --output.",
        "Use --replot to redraw from the saved fits and polynomial templates."]
    lines += ["", "Explicit IR convention", "-"*22,
        json.dumps(data.get("ir_settings", {"bao":104., "ir_cutoff":.4, "ir_compensation":"kaiser"}), sort_keys=True),
        "The standard one-loop compensation includes (b1+f(k)*mu^2)^2.",
        "printed_eq444 and none are sensitivity controls; they do not preserve",
        "the standard one-loop SPT expansion and are not native bug fixes."]
    if data.get("class_regeneration"):
        cc = data["class_regeneration"]
        lines += ["", "Consistently regenerated CLASS", "-"*30,
            f"A_s={cc['A_s']:.15g}; independent sigma8(z=0)={cc['sigma8_z0']:.12g}; sigma8(z=.5)={cc['sigma8_z05']:.12g}.",
            f"omega_b={cc['omega_b']:.15g}; omega_cdm={cc['omega_cdm']:.15g}; no massive neutrinos.",
            "The fixed sigma8 normalization is imposed at z=0 in CLASS, before",
            "fkPT2 evolves the same LCDM input into each modified-gravity model.",
            "All native loops and quadratic bias templates were rebuilt for this",
            "cosmology. CLASS inputs, resolved parameters, logs and z=0/.5 spectra",
            "are retained in the source comparison's class/ directory."]
    if data.get("cosmology_comparison"):
        comparison = data["cosmology_comparison"]
        lines += ["", f"Comparison with saved fit at Omega_m={comparison['cosmology']['Om']:g}", "-"*60,
            "Values are P2 RMS residual [%], previous -> current, at the same",
            "gravity, bias convention, nuisance-sharing policy and fit range.",
            "The spectrum and IR settings may differ; both are recorded in JSON."]
        for row in comparison["rows"]:
            lines.append(f"{row['halo']} {row['fit']:24} {row['model']:16} {row['previous_P2_rms_percent']:.4f} -> {row['P2_rms_percent']:.4f}")
    (out/"fit_report.txt").write_text("\n".join(lines)+"\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-directory", type=Path, default=PROJECT/"Output_SymmetronFull_vs_fast_Om030_z05")
    parser.add_argument("--template-source", type=Path, help="Optional compatible cached quadratic templates; mismatches trigger a rebuild")
    parser.add_argument("--output", type=Path, default=PROJECT/"Output_Symmetron_signed_shot_freebias_Om030_z05")
    parser.add_argument("--baseline-fits", type=Path, default=PROJECT/"Output_Symmetron_bias_EFT_fits_Om030_z05/fit_results.json")
    parser.add_argument("--comparison-fits", type=Path, default=PROJECT/"Output_Symmetron_signed_shot_freebias_Om030_z05/fit_results.json")
    parser.add_argument("--backend-path", type=Path)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--starts", type=int, default=24)
    parser.add_argument("--bao-scale", type=float, default=104., help="BAO separation in Mpc/h; the paper quotes approximately 105")
    parser.add_argument("--ir-cutoff", type=float, default=.4, help="IR integration cutoff in h/Mpc")
    parser.add_argument("--ir-compensation", choices=("kaiser", "printed_eq444", "none"), default="kaiser",
                        help="Standard one-loop Kaiser compensation or explicitly nonstandard sensitivity controls")
    parser.add_argument("--replot", action="store_true")
    args = parser.parse_args()
    source, out = args.input_directory.resolve(), args.output.resolve()
    if out == source or out in source.parents or source in out.parents: parser.error("Use separate non-nested output and input directories")
    if args.starts < 6 or args.threads < 1: parser.error("Require at least six starts and positive threads")
    if not np.isfinite([args.bao_scale,args.ir_cutoff]).all() or args.bao_scale <= 0 or args.ir_cutoff <= 0:
        parser.error("Require a positive BAO scale and IR cutoff")
    ir_settings = dict(bao=args.bao_scale, ir_cutoff=args.ir_cutoff, ir_compensation=args.ir_compensation)
    if not args.replot and (out/"fit_results.json").exists(): parser.error("Completed fits exist; use --replot or a new output directory")
    sys.path.insert(0, str(args.backend_path.resolve() if args.backend_path else PROJECT/"python"))
    fkpt2 = importlib.import_module("fkpt2"); core = importlib.import_module("refit_symmetron_biases")
    paper = importlib.import_module("reproduce_symmetron_paper")
    fixedfit = importlib.import_module("fit_symmetron_full_paper")
    if args.replot:
        data = json.loads((out/"fit_results.json").read_text())
        models = {m: dict(np.load(out/"templates"/f"{m}.npz")) for m in core.MODELS}
        rows = paper.read_rows(out/"published/figure6_absolute.csv")
        cases = {h: {m: core.data_case(paper, m, models[m], rows, h, .04, .17, 65) for m in core.MODELS} for h in ("halos1", "halos2")}
        plot_results(core, paper, data, cases, models, out); report(core, data, out)
        data["plot_script_sha256"] = core.digest(__file__)
        (out/"fit_results.json").write_text(json.dumps(data, indent=2)+"\n")
        print("Replotted", out); return
    record_path = source/"comparison.json"; record = json.loads(record_path.read_text())
    assert record["cosmology"]["Om"] == record["common_parameters"]["Om"]
    assert record["cosmology"]["h"] == record["common_parameters"]["h"]
    assert record["common_parameters"]["zout"] == .5
    assert core.digest(record["input"]) == record["input_sha256"]
    assert core.digest(record["digitization"]["pdf"]) == record["digitization"]["pdf_sha256"]
    out.mkdir(parents=True, exist_ok=True); (out/"published").mkdir(exist_ok=True)
    template_source = args.template_source
    if template_source is None and record["cosmology"]["Om"] == .30:
        template_source = PROJECT/"Output_Symmetron_bias_EFT_fits_Om030_z05/templates"
    if template_source is not None:
        if template_source.resolve() == out/"templates": parser.error("Use a distinct template source")
        if template_source.exists(): shutil.copytree(template_source, out/"templates", dirs_exist_ok=True)
    models = core.build_templates(paper, fixedfit, fkpt2, source, record, out, args.threads, ir_settings=ir_settings)
    for name in ("figure6_absolute.csv", "digitization.json"): shutil.copy2(source/"published"/name, out/"published"/name)
    shutil.copy2(__file__, out/"script_at_compute.py")
    rows = paper.read_rows(out/"published/figure6_absolute.csv")
    baseline_path = args.baseline_fits.resolve()
    previous = json.loads(baseline_path.read_text()) if baseline_path.exists() else None
    if previous and (previous["cosmology"] != record["cosmology"] or previous["input_sha256"] != record["input_sha256"] or ir_settings != dict(bao=104.,ir_cutoff=.4,ir_compensation="kaiser")):
        print("Skipping baseline regression checks: baseline cosmology or spectrum differs", flush=True)
        previous = None
    data = dict(cosmology=record["cosmology"], gravity={m: record["gravity"][m] for m in core.MODELS},
        input=record["input"], input_sha256=record["input_sha256"], source_directory=str(source),
        source_metadata_sha256=core.digest(record_path), backend=str(fkpt2.__file__), backend_sha256=core.digest(fkpt2.__file__),
        fit_range=[.04, .17], samples_per_multipole=65, primary_IR="fk", ir_settings=ir_settings,
        shot_bounds="unbounded signed additive constant", shared_parameters=core.NAMES,
        biases="Independent b1,b2 for each model; bs2=-4*(b1-1)/7, b3nl=32*(b1-1)/315",
        source_sha256={f: core.digest(PROJECT/f) for f in ("examples/refit_symmetron_signed_shot.py", "examples/refit_symmetron_biases.py", "examples/reproduce_symmetron_paper.py")},
        nonlinear_global_optimality_proven=False, native_validation={}, derivative_checks={},
        previous_signed_regression={}, unsigned_baseline_comparison={}, dense_residual_checks={},
        fits={p: {} for p in POLICIES})
    if "class_regeneration" in record: data["class_regeneration"] = record["class_regeneration"]
    if previous: data["baseline_fit_source"] = dict(path=str(baseline_path), sha256=core.digest(baseline_path))
    cases = {}; groups = {**{"separate_"+m: (m,) for m in core.MODELS}, **core.GROUPS}
    for halo in ("halos1", "halos2"):
        cases[halo] = {m: core.data_case(paper, m, models[m], rows, halo, .04, .17, 65) for m in core.MODELS}
        prior = {m: [record["nuisance"][halo]["b1"], record["nuisance"][halo]["b2"]] for m in core.MODELS}
        for p in POLICIES: data["fits"][p][halo] = {}
        for name, names in groups.items():
            problem = core.Problem([cases[halo][m] for m in names], nonnegative_shot=False)
            assert np.isneginf(problem.lower[-1])
            best, found = core.fit_unrestricted(problem, prior, args.starts, 1701)
            if previous:
                old = previous["fits"]["nonnegative_power"][halo][name]
                sol = least_squares(problem.residual, np.asarray(old["z"]), jac=problem.jacobian,
                    bounds=(problem.lower, problem.upper), x_scale="jac", ftol=2e-11, xtol=2e-11, gtol=2e-9, max_nfev=2000)
                found.append(dict(z=sol.x, loss=float(np.sum(problem.residual(sol.x)**2)), success=bool(sol.success),
                    message=sol.message, evaluations=sol.nfev, start="previous_nonnegative_shot"))
                found.sort(key=lambda f: f["loss"]); best = found[0]
            un = core.metrics(problem, best); un["multistart"] = found
            data["fits"]["unrestricted_signed"][halo][name] = un
            pos, candidates = core.fit_positive(problem, prior, best, count=10)
            fit = core.metrics(problem, pos); fit["multistart"] = candidates
            mm, mmfound = core.fit_minimax(problem, prior, pos, positive=True, count=6)
            fit["minimax"] = core.metrics(problem, mm); fit["minimax"]["multistart"] = mmfound
            data["fits"]["nonnegative_power_signed"][halo][name] = fit
            data["derivative_checks"][halo+"/"+name] = core.check_derivatives(problem, np.asarray(fit["z"]))
            print(halo, name, "P2 RMS", {m: round(v["P2"]["rms_percent"], 5) for m, v in fit["metrics"].items()},
                  "Pshot", round(fit["nuisance"]["pshotp"], 4), "best-found worst [%]", round(mm["best_found_worst_percent"], 5), flush=True)
        for policy in POLICIES:
            fits = data["fits"][policy][halo]
            for name, names in core.GROUPS.items():
                separate = sum(fits["separate_"+m]["loss"] for m in names)
                fits[name]["sharing_penalty_percent"] = 100*(fits[name]["loss"]/separate-1)
                assert fits[name]["loss"] >= separate-1e-4, "Refine the separate fit basin"
        if previous:
            checks = {}; data["previous_signed_regression"][halo] = checks
            for name in ("separate_SymmetronFull", "all_three"):
                old = previous["fits"]["signed_shot_control"][halo][name]
                new = data["fits"]["nonnegative_power_signed"][halo][name]
                delta = abs(new["loss"]-old["loss"])/max(1., old["loss"])
                assert delta < 2e-7, (name, delta)
                checks[name] = dict(relative_loss_change=delta)
            data["unsigned_baseline_comparison"][halo] = {}
            for name in groups:
                old = previous["fits"]["nonnegative_power"][halo][name]
                new = data["fits"]["nonnegative_power_signed"][halo][name]
                assert new["loss"] <= old["loss"]+1e-4
                data["unsigned_baseline_comparison"][halo][name] = dict(old_loss=old["loss"], signed_loss=new["loss"])
        # Dense descriptive checks use the same fitted vectors, without a refit.
        dense = {m: core.data_case(paper, m, models[m], rows, halo, .04, .17, 401) for m in core.MODELS}
        data["dense_residual_checks"][halo] = {}
        for name, names in groups.items():
            problem = core.Problem([dense[m] for m in names], nonnegative_shot=False)
            fit = data["fits"]["nonnegative_power_signed"][halo][name]
            data["dense_residual_checks"][halo][name] = core.metrics(problem, {"z": np.asarray(fit["z"]), "loss": fit["loss"]})
        # Native fits check the polynomial response at changed biases and offsets.
        for name, fit in data["fits"]["nonnegative_power_signed"][halo].items():
            for model, metric in fit["metrics"].items():
                b = metric["biases"]
                key = "/".join((halo, name, model))
                data["native_validation"][key] = core.native_check(paper, fkpt2, out/"templates", record,
                    model, b["b1"], b["b2"], np.asarray(fit["theta"]), args.threads, ir_settings=ir_settings)
        for label, fit in (("unrestricted", data["fits"]["unrestricted_signed"][halo]["separate_SymmetronFull"]),
                           ("minimax", data["fits"]["nonnegative_power_signed"][halo]["all_three"]["minimax"])):
            for model in (core.MODELS if label == "minimax" else ("SymmetronFull",)):
                b = fit["metrics"][model]["biases"]
                data["native_validation"]["/".join((halo, label, model))] = core.native_check(paper, fkpt2,
                    out/"templates", record, model, b["b1"], b["b2"], np.asarray(fit["theta"]), args.threads, ir_settings=ir_settings)
        (out/"fit_checkpoint.json").write_text(json.dumps(core.plain(data), indent=2)+"\n")
        print("Native signed-offset checks passed:", halo, flush=True)
    params, primary, vectors, curves = [], [], [], []
    for policy, halos in data["fits"].items():
        for halo, fits in halos.items():
            for name, fit in fits.items():
                vectors.append(dict(policy=policy, halo=halo, fit=name, **fit["nuisance"]))
                folder = out/policy/halo/name; folder.mkdir(parents=True, exist_ok=True)
                for model, metric in fit["metrics"].items():
                    b = metric["biases"]
                    row = dict(policy=policy, halo=halo, fit=name, model=model, **b, **fit["nuisance"])
                    params.append(row)
                    if policy == "nonnegative_power_signed" and (name == "all_three" or name == "separate_"+model): primary.append(row)
                    table = core.spectrum(models[model], b["b1"], b["b2"], np.asarray(fit["theta"]))
                    np.savetxt(folder/f"{model}_multipoles.txt", table, fmt="%.15e", header="k P0 P2 P4")
                    if "minimax" in fit:
                        mm = fit["minimax"]; bm = mm["metrics"][model]["biases"]
                        np.savetxt(folder/f"{model}_best_found_minimax.txt", core.spectrum(models[model], bm["b1"], bm["b2"], np.asarray(mm["theta"])),
                                   fmt="%.15e", header="k P0 P2 P4")
                    for i, item in enumerate(cases[halo][model]["layout"]):
                        q = item["k"]; pred = q*np.interp(q, table[:, 0], table[:, i+1])
                        curves.extend(dict(policy=policy, halo=halo, fit=name, model=model, ell=item["ell"], k=float(k),
                            paper_kP=float(y), fit_kP=float(p), residual_percent=float(100*(p/y-1))) for k, y, p in zip(q, item["reference"], pred))
    for name, values in (("fitted_parameters.csv", params), ("primary_parameters.csv", primary), ("nuisance_vectors.csv", vectors), ("curves.csv", curves)):
        core.save_csv(out/name, values)
    comparison_path = args.comparison_fits.resolve()
    if comparison_path.exists() and comparison_path != out/"fit_results.json":
        earlier = json.loads(comparison_path.read_text())
        if (earlier["cosmology"] != record["cosmology"] or earlier["input_sha256"] != record["input_sha256"]
                or earlier.get("ir_settings",dict(bao=104.,ir_cutoff=.4,ir_compensation="kaiser")) != ir_settings):
            comparison_rows = []
            for halo, fits in data["fits"]["nonnegative_power_signed"].items():
                for name, fit in fits.items():
                    if name != "all_three" and not name.startswith("separate_"): continue
                    for model, metric in fit["metrics"].items():
                        old = earlier["fits"]["nonnegative_power_signed"][halo][name]["metrics"][model]
                        comparison_rows.append(dict(halo=halo, fit=name, model=model,
                            previous_Om=earlier["cosmology"]["Om"], Om=record["cosmology"]["Om"],
                            previous_P0_rms_percent=old["P0"]["rms_percent"], P0_rms_percent=metric["P0"]["rms_percent"],
                            previous_P2_rms_percent=old["P2"]["rms_percent"], P2_rms_percent=metric["P2"]["rms_percent"]))
            data["cosmology_comparison"] = dict(path=str(comparison_path), sha256=core.digest(comparison_path),
                cosmology=earlier["cosmology"], input_sha256=earlier["input_sha256"],
                ir_settings=earlier.get("ir_settings",dict(bao=104.,ir_cutoff=.4,ir_compensation="kaiser")), rows=comparison_rows)
            core.save_csv(out/"cosmology_comparison.csv", comparison_rows)
    data = core.plain(data); data["plot_script_sha256"] = core.digest(__file__)
    (out/"fit_results.json").write_text(json.dumps(data, indent=2)+"\n")
    plot_results(core, paper, data, cases, models, out); report(core, data, out)
    assert core.digest(record_path) == data["source_metadata_sha256"]
    if previous: assert core.digest(baseline_path) == data["baseline_fit_source"]["sha256"]
    print("Saved signed-offset fits to", out, flush=True)


if __name__ == "__main__": main()

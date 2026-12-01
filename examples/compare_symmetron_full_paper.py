#!/usr/bin/env python3
"""Compare full/fast Symmetron, LCDM and F6 against the z=.5 paper figures.

Uses the previously generated Omega_m=.30 CLASS spectrum. All four models
receive the same F6 table nuisance vector within each halo bin, with c_l
used directly as alpha_i, as requested. No fitting is performed.
"""
import argparse
import csv
import hashlib
import importlib
import json
from pathlib import Path
import shutil
import sys
import time
from types import SimpleNamespace

import numpy as np

PROJECT = Path(__file__).resolve().parents[1]
MODELS = {
    "LCDM": {"model": "LCDM"},
    "F6": {"model": "HS", "fR0": 1e-6},
    "Symmetron": {"model": "Symmetron", "modelOptions": "beta0=1,m0=1,a_ssb=0.5"},
    "SymmetronFull": {"model": "SymmetronFull", "modelOptions": "beta0=1,m0=1,a_ssb=0.5"},
}
LABELS = {"LCDM": "ΛCDM", "F6": "F6 (HS)", "Symmetron": "Symmetron fast",
          "SymmetronFull": "SymmetronFull"}
COLORS = {"LCDM": "#424b57", "F6": "#d55e00", "Symmetron": "#0072b2",
          "SymmetronFull": "#8c3ca0"}
REFERENCE = {name: "Symmetron" if name == "SymmetronFull" else name for name in MODELS}


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def statistics(values):
    a = np.asarray(values)
    return {"median_percent": float(np.median(a)),
            "median_absolute_percent": float(np.median(np.abs(a))),
            "rms_percent": float(np.sqrt(np.mean(a*a))),
            "max_absolute_percent": float(np.max(np.abs(a)))}


def write_csv(path, rows):
    with path.open("w") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def model_line(ax, x, y, model, **kwargs):
    return ax.plot(x, y, color=COLORS[model], label=LABELS[model],
                   ls="--" if model == "Symmetron" else "-",
                   lw=2.1 if model == "SymmetronFull" else 1.65,
                   zorder=3 if model == "Symmetron" else 2, **kwargs)


def compare_paper(paper, result, changed, rows, halo, model, residual_rows):
    metrics = {}
    for ell, col in ((0, 1), (2, 2)):
        x, y = paper.reference_curve(rows, halo, REFERENCE[model], ell)
        metrics[f"P{ell}"] = {}
        for upper in (.17, .25):
            q = np.linspace(max(.04, x[0]), min(upper, x[-1]), 401)
            ref = np.interp(q, x, y)
            native = q*np.interp(q, result.multipoles[:, 0], result.multipoles[:, col])
            pred = q*np.interp(q, changed[:, 0], changed[:, col])
            metrics[f"P{ell}"][str(upper)] = {
                "actual_k_range": [float(q[0]), float(q[-1])],
                "paper_fk_IR": statistics(100*(pred/ref-1)),
                "native_f0_IR": statistics(100*(native/ref-1)),
            }
            if upper == .25:
                residual_rows.extend(dict(halo=halo, model=model, reference_model=REFERENCE[model],
                    ell=ell, k=float(k), paper_kP=float(r), prediction_kP=float(p),
                    native_kP=float(n), residual_percent=float(100*(p/r-1)))
                    for k, r, p, n in zip(q, ref, pred, native))
    return metrics


def plot_all(paper, results, references, growth_rows, out):
    plt = paper.plt
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
                         "axes.labelsize": 11, "svg.fonttype": "none"})
    fig, axes = plt.subplots(2, 1, figsize=(10.5, 7.5), sharex=True,
                            gridspec_kw={"height_ratios": [3, 1.25]})
    fig.subplots_adjust(left=.10, right=.97, bottom=.13, top=.80, hspace=.08)
    fig.suptitle("Linear growth at z = 0.5", x=.10, y=.97, ha="left", fontsize=18, weight="bold")
    fig.text(.10, .925, "Ωm = 0.30, Ωb = 0.046, h = 0.697, ns = 0.971, σ8(z=0) = 0.848", fontsize=10)
    fig.text(.10, .885, "SymmetronFull and fast Symmetron have identical f(k). Circles: digitized Fig. 3.", fontsize=10)
    q = np.geomspace(.02, .25, 501)
    for model, item in results["halos1"].items():
        a = item["result"].linear
        model_line(axes[0], q, np.interp(np.log(q), np.log(a[:, 0]), a[:, 2]), model)
        x, y = paper.series(growth_rows, {"model": REFERENCE[model]}, "f")
        keep = (x >= .02)&(x <= .25); x, y = x[keep], y[keep]
        if model != "SymmetronFull":
            axes[0].errorbar(x[::4], y[::4], yerr=.000604, fmt="o", mfc="white",
                color=COLORS[model], ms=4, mew=.8, lw=.65, alpha=.9)
        pred = np.interp(np.log(x), np.log(a[:, 0]), a[:, 2])
        model_line(axes[1], x, 100*(pred/y-1), model)
    axes[0].set_ylabel(r"$f(k)$")
    axes[1].set_ylabel("Residual / paper [%]")
    axes[1].set_xlabel(r"$k\ [h\,\mathrm{Mpc}^{-1}]$")
    axes[1].axhline(0, color="gray", lw=.8)
    for ax in axes:
        ax.set_xscale("log"); ax.set_xlim(.02, .25); ax.grid(alpha=.2)
    axes[0].legend(ncol=2, frameon=False, loc="upper left")
    fig.text(.10, .035, "Paper: Morales-Navarrete & Cervantes-Cota, arXiv:2506.09304v3 (CC BY 4.0).", fontsize=8)
    fig.text(.10, .014, "Reference points are raster estimates; growth-reading uncertainty ≈ 0.00060.", fontsize=8)
    paper.save(fig, out, "growth_vs_paper")

    fig, axes = plt.subplots(3, 2, figsize=(12, 10.3), sharex=True)
    fig.subplots_adjust(left=.09, right=.98, bottom=.105, top=.82, hspace=.27, wspace=.24)
    fig.suptitle("Full and fast Symmetron versus ΛCDM and F6", x=.09, y=.98,
                 ha="left", fontsize=17, weight="bold")
    fig.text(.09, .941, "z = 0.5, Ωm = 0.30 | Same F6-table nuisance values for every model within each halo bin", fontsize=10)
    fig.text(.09, .908, "cℓ assigned directly to αi; no refitting; zero shot noise. MG multipoles use the paper's f(k) IR damping.", fontsize=9.5)
    fig.text(.09, .036, "Circles: Fig. 6 (ΛCDM / F6 / Symmetron fast); the paper supplies no P4 curve or absolute full-kernel curve here.", fontsize=8.5)
    fig.text(.09, .015, "The paper uses Ωm = 0.281 and a different ΛCDM nuisance vector. Shaded region: k > 0.17 h/Mpc.", fontsize=8.5)
    for j, halo in enumerate(results):
        for i, ell in enumerate((0, 2, 4)):
            ax = axes[i, j]
            for model, item in results[halo].items():
                a = item["paper_ir"]
                model_line(ax, a[:, 0], a[:, 0]*a[:, i+1], model)
                if ell != 4 and model != "SymmetronFull":
                    x, y = paper.reference_curve(references, halo, model, ell)
                    sel = np.arange(0, len(x), max(1, len(x)//27))
                    ax.plot(x[sel], y[sel], "o", mfc="white", color=COLORS[model],
                            ms=3.5, mew=.8, alpha=.85)
            ax.set_title(f"{halo.capitalize()} · $P_{ell}$" + (" (prediction only)" if ell == 4 else ""))
            ax.set_ylabel(rf"$kP_{ell}(k)\ [(\mathrm{{Mpc}}/h)^2]$")
            ax.axvspan(.17, .25, color="gray", alpha=.07)
            ax.set_xlim(.025, .25); ax.grid(alpha=.2)
            if i == 2: ax.set_xlabel(r"$k\ [h\,\mathrm{Mpc}^{-1}]$")
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="upper center",
               bbox_to_anchor=(.53, .88), ncol=4, frameon=False)
    paper.save(fig, out, "multipoles_vs_paper")

    fig, axes = plt.subplots(2, 2, figsize=(12, 7.8), sharex=True)
    fig.subplots_adjust(left=.09, right=.98, bottom=.13, top=.80, hspace=.27, wspace=.25)
    fig.suptitle("Multipole residuals against the published curves", x=.09, y=.97,
                 ha="left", fontsize=17, weight="bold")
    fig.text(.09, .921, "z = 0.5, Ωm = 0.30 | Common F6-table nuisance values; cℓ directly as αi; no refitting", fontsize=10)
    fig.text(.09, .034, "Both Symmetron calculations are compared with the same published fast-Symmetron curve in Fig. 6.", fontsize=8.5)
    fig.text(.09, .013, "Uniform residual samples are descriptive shape diagnostics, not independent measurements or statistical χ².", fontsize=8.5)
    for j, halo in enumerate(results):
        for i, ell in enumerate((0, 2)):
            ax = axes[i, j]
            for model, item in results[halo].items():
                x, y = paper.reference_curve(references, halo, REFERENCE[model], ell)
                q = np.linspace(max(.04, x[0]), min(.25, x[-1]), 401)
                ref = np.interp(q, x, y); a = item["paper_ir"]
                model_line(ax, q, 100*(q*np.interp(q, a[:, 0], a[:, i+1])/ref-1), model)
            ax.axhline(0, color="gray", lw=.8); ax.axvspan(.17, .25, color="gray", alpha=.07)
            ax.set_title(f"{halo.capitalize()} · $P_{ell}$")
            ax.set_ylabel("(prediction / paper − 1) [%]")
            ax.set_xlim(.04, .25); ax.grid(alpha=.2)
            if i == 1: ax.set_xlabel(r"$k\ [h\,\mathrm{Mpc}^{-1}]$")
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="upper center",
               bbox_to_anchor=(.53, .875), ncol=4, frameon=False)
    paper.save(fig, out, "multipole_residuals")
    for ax in axes.flat:
        values = np.concatenate([np.asarray(line.get_ydata())[np.asarray(line.get_xdata()) <= .17]
                                 for line in ax.lines[:4]])
        lower, upper = min(0., float(values.min())), max(0., float(values.max()))
        pad = .06*(upper-lower)
        ax.set_xlim(.04, .17); ax.set_ylim(lower-pad, upper+pad)
    paper.save(fig, out, "multipole_residuals_k017")

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.8), sharex=True)
    fig.subplots_adjust(left=.08, right=.98, bottom=.19, top=.74, wspace=.24)
    fig.suptitle("Effect of the full Symmetron kernels", x=.08, y=.97,
                 ha="left", fontsize=17, weight="bold")
    fig.text(.08, .90, "Identical linear growth, input spectrum and nuisance values | z = 0.5, Ωm = 0.30", fontsize=10)
    fig.text(.08, .83, "The counterterms are fixed; the paper's Fig. 5 adds a fitted correction to the fast kernels.", fontsize=9.5)
    for ax, (halo, models) in zip(axes, results.items()):
        a, b = (models[name]["paper_ir"] for name in ("SymmetronFull", "Symmetron"))
        keep = (a[:, 0] >= .025)&(a[:, 0] <= .25)
        for ell, col, color in ((0, 1, "#d55e00"), (2, 2, "#0072b2"), (4, 3, "#009e73")):
            ax.plot(a[keep, 0], 100*(a[keep, col]/b[keep, col]-1), color=color, lw=1.8, label=rf"$P_{ell}$")
        ax.axhline(0, color="gray", lw=.8); ax.axvspan(.17, .25, color="gray", alpha=.07)
        ax.set_title(halo.capitalize()); ax.grid(alpha=.2); ax.set_xlim(.025, .25)
        ax.set_ylabel("(full / fast − 1) [%]"); ax.set_xlabel(r"$k\ [h\,\mathrm{Mpc}^{-1}]$")
    axes[0].legend(frameon=False, ncol=3)
    paper.save(fig, out, "full_vs_fast")


def write_report(record, out):
    lines = ["Full and fast Symmetron versus LCDM and F6 at z=0.5", "="*58, "",
        "Omega_m=.30, Omega_b=.046, h=.697, n_s=.971, sigma8(z=0)=.848.",
        "The prior diagnostic CLASS spectrum is reused, with its checksum verified.",
        "Each halo bin uses its F6 table bias/EFT vector for ALL FOUR models.",
        "c_l values are used directly as alpha_i. Shot noise is zero. No refitting.",
        "Symmetron models: beta0=1, m0=1 h/Mpc, a_ssb=.5, screening=1.",
        "F6 uses the existing HS addon, n=1, |fR0|=1e-6.", "",
        "The primary plots use f(k) in the MG IR damping, matching the paper's",
        "prescription. Native f0-IR multipoles are saved and measured separately.",
        "Independent RSD assembly is first checked against each native result.", "",
        "Reference: supplied arXiv:2506.09304v3, Figs.3 and 6 (CC BY 4.0).",
        "These are calibrated raster curves, not author numerical tables.",
        "Fig.6 uses fast Symmetron. The Full prediction is compared against that",
        "same curve; this does not validate the full kernels against full-kernel data.",
        "The paper quotes Omega_m=.281, and its LCDM nuisance vector differs from",
        "the common F6 vector requested here. This is a controlled comparison,",
        "rather than a rerun with all the paper's original settings.",
        "The paper provides P0/P2 here; P4 is shown only as a prediction.", "",
        "Common nuisance parameters by halo bin", "-"*39]
    for halo, params in record["nuisance"].items():
        lines.append(halo+": "+", ".join(f"{k}={v:.10g}" for k, v in params.items()))
    lines += ["", "Growth residuals / Fig.3 (.02<=k<=.20, available raster coverage)",
              "model               median [%]      RMS [%]    max |error| [%]"]
    for model, item in record["growth"].items():
        s = item["0.2"]["statistics"]
        lines.append(f"{model:19} {s['median_percent']:11.4f} {s['rms_percent']:12.4f} {s['max_absolute_percent']:16.4f}")
    lines += ["", "Multipole residuals / Fig.6 (.04<=k<=.17 h/Mpc), f(k)-IR",
              "halo     model               median P0[%]   median P2[%]    RMS P2[%]   max |P2|[%]"]
    for halo, models in record["comparisons"].items():
        for model, item in models.items():
            p0, p2 = (item[f"P{ell}"]["0.17"]["paper_fk_IR"] for ell in (0, 2))
            lines.append(f"{halo:8} {model:19} {p0['median_percent']:13.3f} {p2['median_percent']:14.3f} {p2['rms_percent']:12.3f} {p2['max_absolute_percent']:14.3f}")
    lines += ["", "Full versus fast, maximum absolute fractional difference [%]",
              "halo     upper k       P0          P2          P4"]
    for halo, ranges in record["full_vs_fast"].items():
        for upper, item in ranges.items():
            lines.append(f"{halo:8} {upper:7} "+" ".join(f"{item[f'P{ell}']['max_absolute_percent']:11.4f}" for ell in (0, 2, 4)))
    lines += ["", "Checks", "-"*6,
        "Full and fast linear tables agree exactly, including P_L, D(k) and f(k).",
        f"Largest native RSD reconstruction error / P0: {record['max_reconstruction_error_relative_to_P0']:.3e}.",
        "The growing-mode full GR control is compared with native LCDM, allowing",
        "for the previously documented legacy third-order initialization transient.",
        json.dumps(record["numerical_checks"], indent=2), "",
        "comparison.json: complete settings, residual metrics, timings and checksums.",
        "model subdirectories: linear, both loop tables, native and paper-IR multipoles.",
        "growth_vs_paper, multipoles_vs_paper, multipole_residuals and full_vs_fast:",
        "PNG/SVG plots. All residual and selected-scale data are also saved as CSV.", "",
        "Reproduce: python3 examples/compare_symmetron_full_paper.py --threads 4", "",
        "Full means one-loop Eulerian kernels under quasi-static tracking, weak",
        "conformal coupling and flat LCDM background assumptions. The F6 addon",
        "retains its existing fkPT nonlinear-kernel approximation."]
    (out/"comparison_report.txt").write_text("\n".join(lines)+"\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, default=PROJECT/"Output_Symmetron_Om030_direct_alpha_z05")
    parser.add_argument("--output", type=Path, default=PROJECT/"Output_SymmetronFull_vs_fast_Om030_z05")
    parser.add_argument("--backend-path", type=Path, help="Optional directory containing an isolated fkpt2 extension build")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--skip-numerical-checks", action="store_true")
    parser.add_argument("--replot", action="store_true", help="Regenerate figures from completed saved tables")
    args = parser.parse_args()
    if args.threads < 1: parser.error("threads must be positive")
    base, out = args.baseline.resolve(), args.output.resolve()
    if out == base or base in out.parents or out in base.parents:
        parser.error("Use a separate non-nested output directory")
    sys.path.insert(0, str(args.backend_path.resolve() if args.backend_path else PROJECT/"python"))
    fkpt2 = importlib.import_module("fkpt2")
    paper = importlib.import_module("reproduce_symmetron_paper")
    assert "SymmetronFull" in fkpt2.available_models(), "Build the full addon first"
    if args.replot:
        record = json.loads((out/"comparison.json").read_text())
        results = {halo: {model: {
            "result": SimpleNamespace(linear=np.loadtxt(out/halo/model/"linear.txt")),
            "paper_ir": np.loadtxt(out/halo/model/"multipoles_paper_fk_IR.txt")}
            for model in models} for halo, models in record["results"].items()}
        plot_all(paper, results, paper.read_rows(out/"published/figure6_absolute.csv"),
                 paper.read_rows(out/"published/figure3_growth_z05.csv"), out)
        record["plot_script_sha256"] = digest(__file__)
        record["source_sha256_note"] = "Source hashes were captured at calculation time; plot_script_sha256 identifies the rendering version."
        snapshot = out/"comparison_script_at_compute.py"
        if snapshot.exists(): record["calculation_script_snapshot"] = str(snapshot)
        (out/"comparison.json").write_text(json.dumps(record, indent=2)+"\n")
        write_report(record, out)
        print("Replotted saved comparison in", out)
        return
    meta_path = base/"diagnostic.json"
    old = json.loads(meta_path.read_text())
    assert old["cosmology"]["Om"] == .30 and old["common_parameters"]["zout"] == .5
    assert digest(old["input"]) == old["input_sha256"]
    assert digest(old["digitization"]["pdf"]) == old["digitization"]["pdf_sha256"]
    out.mkdir(parents=True, exist_ok=True)
    shutil.copy2(__file__, out/"comparison_script_at_compute.py")
    for folder in ("published", "class"): (out/folder).mkdir(exist_ok=True)
    for name in ("figure3_growth_z05.csv", "figure6_absolute.csv", "digitization.json"):
        shutil.copy2(base/"published"/name, out/"published"/name)
    for path in (base/"class").glob("diagnostic*"):
        if path.is_file(): shutil.copy2(path, out/"class"/path.name)
    source = out/"class"/Path(old["input"]).name
    k, pk = np.loadtxt(source, unpack=True)
    common = {**old["common_parameters"], "Nk": 301, "nquadSteps": 800,
              "eps": 1e-9, "numberThreads": args.threads}
    nuisance = {halo: {**old["results"][halo]["F6"]["parameters"],
                       "pshotp": 0., "alpha0shot": 0., "alpha2shot": 0.} for halo in paper.TABLE1}
    record = {"cosmology": old["cosmology"], "common_parameters": common,
        "nuisance": nuisance, "nuisance_policy": "Identical F6-table vector for all four models within each halo bin; c_l directly as alpha_i; no refitting",
        "gravity": MODELS, "input": str(source), "input_sha256": digest(source),
        "baseline": str(base), "baseline_metadata_sha256": digest(meta_path),
        "backend": str(Path(fkpt2.__file__).resolve()), "backend_sha256": digest(fkpt2.__file__),
        "digitization": old["digitization"], "paper_reference_model": REFERENCE,
        "primary_IR": "f(k) for MG, f0 for LCDM; native f0-IR also saved",
        "source_sha256": {str(p): digest(PROJECT/p) for p in (
            Path("addons/model_SymmetronFull/model_symmetron_full.c"),
            Path("addons/model_Symmetron/model_symmetron.c"), Path("source/kfunctions.c"),
            Path("source/rsd.c"), Path("examples/reproduce_symmetron_paper.py"),
            Path("examples/compare_symmetron_full_paper.py"))},
        "results": {}, "growth": {}, "comparisons": {}, "full_vs_fast": {},
        "numerical_checks": {}, "max_reconstruction_error_relative_to_P0": 0.}
    references = paper.read_rows(out/"published/figure6_absolute.csv")
    growth_rows = paper.read_rows(out/"published/figure3_growth_z05.csv")
    results, residuals, selected, growth_values, difference_values = {}, [], [], [], []
    for halo in nuisance:
        results[halo] = {}; record["results"][halo] = {}; record["comparisons"][halo] = {}
        for model, gravity in MODELS.items():
            par = {**common, **nuisance[halo], **gravity}
            start = time.monotonic()
            print(f"Running {halo} {model} ...", flush=True)
            result = fkpt2.compute(k, pk, parameters=par)
            seconds = time.monotonic()-start
            const_model = REFERENCE[model]
            constants = old["results"][halo][const_model]["constants"]
            original, _ = paper.reconstruct(result, nuisance[halo], constants=constants)
            error = float(np.max(np.abs(original[:, 1:]-result.multipoles[:, 1:])/np.abs(result.multipoles[:, 1:2])))
            assert error < 2e-5, (halo, model, error)
            changed, _ = paper.reconstruct(result, nuisance[halo], rate="fk", constants=constants)
            changed[:, 1:] += result.multipoles[:, 1:]-original[:, 1:]
            assert np.isfinite(changed).all()
            results[halo][model] = {"result": result, "paper_ir": changed}
            record["max_reconstruction_error_relative_to_P0"] = max(error, record["max_reconstruction_error_relative_to_P0"])
            record["results"][halo][model] = {"parameters": par, "f0": result.f0,
                "sigma8_z05": result.sigma8, "seconds": seconds,
                "constants": constants, "reconstruction_error_relative_to_P0": error}
            record["comparisons"][halo][model] = compare_paper(paper, result, changed, references, halo, model, residuals)
            folder = out/halo/model; folder.mkdir(parents=True, exist_ok=True)
            for field in ("linear", "kfunctions", "kfunctions_nw"):
                np.savetxt(folder/f"{field}.txt", getattr(result, field), fmt="%.15e", header=" ".join(fkpt2.column_names(field)))
            np.savetxt(folder/"multipoles_native_f0_IR.txt", result.multipoles, fmt="%.15e", header="k P0 P2 P4")
            np.savetxt(folder/"multipoles_paper_fk_IR.txt", changed, fmt="%.15e", header="k P0 P2 P4")
            for q in (.05, .10, .15, .17, .20, .25):
                selected.append({"halo": halo, "model": model, "k": q,
                    "f": float(np.interp(np.log(q), np.log(result.linear[:, 0]), result.linear[:, 2])),
                    **{f"P{ell}": float(np.interp(q, changed[:, 0], changed[:, col])) for ell, col in ((0, 1), (2, 2), (4, 3))}})
            print(f"Finished {halo} {model}: {seconds:.2f}s", flush=True)
        a, b = (results[halo][name] for name in ("SymmetronFull", "Symmetron"))
        np.testing.assert_array_equal(a["result"].linear, b["result"].linear)
        record["full_vs_fast"][halo] = {}
        for upper in (.17, .25):
            keep = (a["paper_ir"][:, 0] >= .04)&(a["paper_ir"][:, 0] <= upper)
            record["full_vs_fast"][halo][str(upper)] = {f"P{ell}": statistics(100*(a["paper_ir"][keep, col]/b["paper_ir"][keep, col]-1))
                for ell, col in ((0, 1), (2, 2), (4, 3))}
        for q, af, bf in zip(a["paper_ir"][:, 0], a["paper_ir"][:, 1:], b["paper_ir"][:, 1:]):
            difference_values.append({"halo": halo, "k": float(q),
                **{f"P{ell}_full_over_fast_minus_one_percent": float(100*(af[col]/bf[col]-1)) for ell, col in ((0, 0), (2, 1), (4, 2))}})
        if not args.skip_numerical_checks:
            checks = {}; record["numerical_checks"][halo] = checks
            reference = a["result"].multipoles[::15]
            for name, settings in (("nquad600_vs800", {"nquadSteps": 600}),
                                   ("bsstep_eps1e10_vs_rkqs_eps1e9", {"integration_method": "bsstep", "eps": 1e-10})):
                varied = fkpt2.compute(k, pk, parameters={**common, **nuisance[halo], **MODELS["SymmetronFull"], "Nk": 21, **settings})
                np.testing.assert_allclose(varied.multipoles[:, 0], reference[:, 0], rtol=2e-14, atol=0)
                checks[name] = {}
                for upper in (.17, .25):
                    keep = (reference[:, 0] >= .04)&(reference[:, 0] <= upper)
                    checks[name][str(upper)] = {f"P{ell}_max_change_percent": float(np.max(np.abs(varied.multipoles[keep, col]/reference[keep, col]-1))*100)
                        for ell, col in ((0, 1), (2, 2), (4, 3))}
            gr = fkpt2.compute(k, pk, parameters={**common, **nuisance[halo], "model": "SymmetronFull", "modelOptions": "beta0=0"})
            lcdm = results[halo]["LCDM"]["result"]
            keep = (gr.multipoles[:, 0] >= .04)&(gr.multipoles[:, 0] <= .25)
            checks["GR_control_vs_native_LCDM"] = {f"P{ell}_max_change_percent": float(np.max(np.abs(gr.multipoles[keep, col]/lcdm.multipoles[keep, col]-1))*100)
                for ell, col in ((0, 1), (2, 2), (4, 3))}
        # Write a checkpoint before starting the next expensive full run.
        (out/"comparison_checkpoint.json").write_text(json.dumps(record, indent=2)+"\n")
    for model, item in results["halos1"].items():
        a = item["result"].linear
        x, y = paper.series(growth_rows, {"model": REFERENCE[model]}, "f")
        record["growth"][model] = {}
        for upper in (.20, .25):
            keep = (x >= .02)&(x <= upper); q, obs = x[keep], y[keep]
            pred = np.interp(np.log(q), np.log(a[:, 0]), a[:, 2])
            record["growth"][model][str(upper)] = {"actual_k_range": [float(q[0]), float(q[-1])],
                "statistics": statistics(100*(pred/obs-1)), "f0": item["result"].f0}
            if upper == .25:
                growth_values.extend({"model": model, "reference_model": REFERENCE[model], "k": float(k),
                    "paper_f": float(ref), "prediction_f": float(p), "residual_percent": float(100*(p/ref-1))}
                    for k, ref, p in zip(q, obs, pred))
    record["plot_script_sha256"] = digest(__file__)
    record["calculation_script_snapshot"] = str(out/"comparison_script_at_compute.py")
    plot_all(paper, results, references, growth_rows, out)
    for name, values in (("published_curve_residuals.csv", residuals), ("growth_residuals.csv", growth_values),
                         ("selected_scales.csv", selected), ("full_vs_fast.csv", difference_values)):
        write_csv(out/name, values)
    (out/"comparison.json").write_text(json.dumps(record, indent=2)+"\n")
    write_report(record, out)
    assert digest(meta_path) == record["baseline_metadata_sha256"]
    print("Saved comparison to", out, flush=True)


if __name__ == "__main__":
    main()

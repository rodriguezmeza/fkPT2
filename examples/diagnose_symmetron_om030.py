#!/usr/bin/env python3
"""Run the requested Omega_m=.30, table-c_l-as-alpha z=.5 diagnostic.

Regenerates CLASS at fixed Omega_b, h, n_s and sigma8(z=0), and keeps all
other nuisance/gravity settings from the published-cosmology comparison.
The original comparison is read only. Outputs explicitly identify this
as a diagnostic with altered cosmology and counterterm assignments.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import re
import shutil

import numpy as np
from scipy.interpolate import CubicSpline

import reproduce_symmetron_paper as paper
from audit_symmetron_conventions import sigma8


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def parameters(row):
    values = paper.nuisance(row)
    values.update(alpha0=row[2], alpha2=row[3], alpha4=row[4])
    return values


def measure(result, changed, rows, halo, model):
    measurements, residuals = {}, []
    for ell, col in ((0, 1), (2, 2)):
        x, y = paper.reference_curve(rows, halo, model, ell)
        terms = {}
        for upper in (.17, .25):
            grid = np.linspace(max(.04, x[0]), min(upper, x[-1]), 401)
            obs = np.interp(grid, x, y)
            native = grid*np.interp(grid, result.multipoles[:, 0], result.multipoles[:, col])
            alternate = grid*np.interp(grid, changed[:, 0], changed[:, col])
            terms[str(upper)] = dict(actual_k_range=[float(grid[0]), float(grid[-1])],
                native=paper.stats(100*(native/obs-1)), fk_IR=paper.stats(100*(alternate/obs-1)))
            if upper == .17:
                for k, ref, pred, alt in zip(grid, obs, native, alternate):
                    residuals.append(dict(halo=halo, model=model, ell=ell, k=float(k),
                        paper_kP=float(ref), diagnostic_kP=float(pred), fk_IR_kP=float(alt)))
        measurements[f"P{ell}"] = terms
    return measurements, residuals


def numerical_checks(binary, out, record, results):
    """Vary loop resolution and CLASS sampling with the diagnostic fixed."""
    dense = paper.generate_class(binary, out, "dense", {
        "omega_cdm": (.30-paper.COSMOLOGY["Omega_b"])*paper.COSMOLOGY["h"]**2,
        "k_scalar_k_per_decade_for_pk": 100, "k_scalar_k_per_decade_for_bao": 200})
    k, pk = np.loadtxt(record["input"], unpack=True)
    kd, pd = np.loadtxt(dense, unpack=True)
    checks = dict(description="Maximum P0/P2 changes for .04<=k<=.17 h/Mpc",
                  dense_input_sha256=digest(dense), results={})
    for halo in paper.TABLE1:
        checks["results"][halo] = {}
        for model, gravity in paper.GRAVITY.items():
            par = {**record["common_parameters"], **gravity, **record["results"][halo][model]["parameters"]}
            reference = results[halo][model].multipoles
            keep = (reference[:, 0] >= .04)&(reference[:, 0] <= .17)
            variants = {
                "nquad600_vs800": paper.fkpt2.compute(k, pk, parameters={**par, "nquadSteps": 600}).multipoles,
                "dense_CLASS_vs_default": paper.fkpt2.compute(kd, pd, parameters=par).multipoles,
            }
            checks["results"][halo][model] = {}
            for label, value in variants.items():
                np.testing.assert_allclose(value[:, 0], reference[:, 0], rtol=2e-14)
                checks["results"][halo][model][label] = {
                    f"P{ell}_max_change_percent": float(np.max(np.abs(value[keep, col]/reference[keep, col]-1))*100)
                    for ell, col in ((0, 1), (2, 2))}
    return checks


def plot(results, previous, rows, growth_rows, out):
    plt = paper.plt
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
                         "axes.labelsize": 11, "svg.fonttype": "none"})
    fig, axes = plt.subplots(2, 3, figsize=(13, 6.5), sharex=True,
                            gridspec_kw={"height_ratios": [3, 1.3]})
    fig.subplots_adjust(left=.07, right=.98, bottom=.11, top=.79, wspace=.25, hspace=.1)
    fig.suptitle("Growth at z = 0.5: Ωm = 0.30 diagnostic versus Fig. 3",
                 x=.07, y=.97, ha="left", fontsize=17, weight="bold")
    fig.text(.07, .92, "Solid: new Ωm = 0.30 run | dashed: previous Ωm = 0.281 | circles: digitized paper", fontsize=10)
    for j, model in enumerate(paper.GRAVITY):
        result = results["halos1"][model]
        old = previous["halos1"][model]["linear"]
        x, y = paper.series(growth_rows, dict(model=model), "f")
        keep = (x >= .02)&(x <= .25)
        x, y = x[keep], y[keep]
        grid = np.geomspace(.02, .25, 251)
        native = np.interp(np.log(grid), np.log(result.linear[:, 0]), result.linear[:, 2])
        baseline = np.interp(np.log(grid), np.log(old[:, 0]), old[:, 2])
        color = paper.COLORS[model]
        axes[0, j].plot(grid, native, color=color, lw=2)
        axes[0, j].plot(grid, baseline, color=color, ls="--", alpha=.65)
        axes[0, j].errorbar(x[::4], y[::4], yerr=.00065, fmt="o", mfc="white", ms=4, color=color, lw=.7)
        axes[0, j].set_title(paper.LABELS[model])
        axes[1, j].plot(x, 100*(np.interp(np.log(x), np.log(grid), native)/y-1), color=color)
        axes[1, j].plot(x, 100*(np.interp(np.log(x), np.log(grid), baseline)/y-1), color=color, ls="--", alpha=.65)
        axes[1, j].axhline(0, color="gray", lw=.8)
        axes[1, j].set_xlabel(r"$k\ [h\,\mathrm{Mpc}^{-1}]$")
        for ax in axes[:, j]:
            ax.set_xscale("log"); ax.set_xlim(.02, .25); ax.grid(alpha=.2)
    axes[0, 0].set_ylabel(r"$f(k)$")
    axes[1, 0].set_ylabel("Residual / paper [%]")
    fig.text(.07, .025, "Reference: Morales-Navarrete & Cervantes-Cota, arXiv:2506.09304v3, Fig. 3 (CC BY 4.0); raster estimates.", fontsize=8)
    paper.save(fig, out, "growth_diagnostic")

    for residual in (False, True):
        fig, axes = plt.subplots(2, 2, figsize=(12.5, 7.5), sharex=True)
        fig.subplots_adjust(left=.08, right=.98, bottom=.12, top=.78, wspace=.23, hspace=.28)
        title = "Multipole residuals" if residual else "Multipoles versus published Fig. 6"
        fig.suptitle(f"{title}: Ωm = 0.30, table cℓ used as αi", x=.08, y=.97,
                     ha="left", fontsize=16, weight="bold")
        fig.text(.08, .915, "New CLASS spectrum: Ωb = 0.046, h = 0.697, ns = 0.971, σ8(z=0) = 0.848", fontsize=10)
        fig.text(.08, .875, "Solid: requested diagnostic | dashed: previous Ωm = 0.281 with Legendre conversion"+
                 ("" if residual else " | circles: paper"), fontsize=9.5)
        fig.text(.08, .035, "P0: stochastic contribution set to zero. Shaded range: k > 0.17 h/Mpc. No nuisance refitting.", fontsize=9)
        fig.text(.08, .012, "Reference: Morales-Navarrete & Cervantes-Cota, arXiv:2506.09304v3, Fig. 6 (CC BY 4.0); raster estimates.", fontsize=8)
        for j, halo in enumerate(paper.TABLE1):
            for i, ell in enumerate((0, 2)):
                ax = axes[i, j]
                for model in paper.GRAVITY:
                    new = results[halo][model].multipoles
                    old = previous[halo][model]["multipoles"]
                    x, y = paper.reference_curve(rows, halo, model, ell)
                    col = i+1
                    color = paper.COLORS[model]
                    if residual:
                        q = np.linspace(max(.04, x[0]), min(.25, x[-1]), 501)
                        obs = np.interp(q, x, y)
                        ax.plot(q, 100*(q*np.interp(q, new[:, 0], new[:, col])/obs-1), color=color, lw=1.8, label=paper.LABELS[model])
                        ax.plot(q, 100*(q*np.interp(q, old[:, 0], old[:, col])/obs-1), color=color, ls="--", alpha=.6)
                    else:
                        ax.plot(new[:, 0], new[:, 0]*new[:, col], color=color, lw=1.8, label=paper.LABELS[model])
                        ax.plot(old[:, 0], old[:, 0]*old[:, col], color=color, ls="--", alpha=.5, lw=1.2)
                        sample = np.arange(0, len(x), max(1, len(x)//32))
                        ax.plot(x[sample], y[sample], "o", mfc="white", ms=3.4, mew=.8, color=color)
                if residual:
                    ax.axhline(0, color="gray", lw=.8)
                ax.axvspan(.17, .25, color="gray", alpha=.07)
                ax.set_title(f"{halo.capitalize()} · P{ell}")
                ax.set_xlim(.04 if residual else .025, .25)
                ax.grid(alpha=.2)
                ax.set_ylabel("(fkPT2 / paper − 1) [%]" if residual else
                              rf"$kP_{ell}(k)\ [(\mathrm{{Mpc}}/h)^2]$")
                if i == 1:
                    ax.set_xlabel(r"$k\ [h\,\mathrm{Mpc}^{-1}]$")
        fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="upper center",
                   bbox_to_anchor=(.55, .85), ncol=3, frameon=False)
        paper.save(fig, out, "multipole_residuals" if residual else "multipoles_diagnostic")


def write_report(record, out):
    lines = ["Omega_m=0.30, c_l directly as alpha_i: requested diagnostic", "========================================================", "",
        "This changes both the Section 5 cosmology and the interpretation of the",
        "nuisance table. It tests the requested hypothesis; it does not establish",
        "the authors' settings. The published-cosmology comparison is preserved.", "",
        "CLASS was rerun with Omega_m=.30, Omega_b=.046, h=.697, n_s=.971,",
        "sigma8(z=0)=.848, flat geometry, N_ncdm=0, N_ur=3.046. Input P(k) is",
        "at z=.5, in h/Mpc and (Mpc/h)^3. Fixing sigma8 today changes A_s when",
        "Omega_m changes. The MG/GR growth boost is evaluated at the same z=.5.",
        f"New input SHA256: {record['input_sha256']}",
        f"CLASS A_s: {record['class_As']:.12e}",
        f"Independent CLASS sigma8(z=0): {record['class_sigma8_z0']:.10f}",
        f"Independent CLASS sigma8(z=.5): {record['class_sigma8_z05']:.10f}", "",
        "For each halo/model, alpha0=c0, alpha2=c2, alpha4=c4, without Legendre",
        "conversion. b1, b2, ctilde and co-evolution biases are unchanged. Native",
        "ctilde still includes sigma_v^4. All stochastic contributions are zero,",
        "as in the previous comparison, because halo densities are unavailable.",
        "F6: n=1, |fR0|=1e-6. Symmetron: beta0=1, m0=1 h/Mpc, a_ssb=.5.",
        "eps=1e-9, Nk=301, nquadSteps=800. No nuisance fitting is performed.", "",
        "Growth residuals versus Fig.3", "----------------------------",
        "Residual is 100*(fkPT2/paper-1), using available digitized points",
        "within .02<=k<=.2 h/Mpc. Pixel uncertainty is about .00060 in f.",
        "model         f0         median signed [%] median absolute [%] max absolute [%]"]
    for model, item in record["growth"].items():
        s = item["diagnostic"]
        lines.append(f"{model:11} {item['f0']:.8f} {s['median_percent']:17.3f} {s['median_absolute_percent']:19.3f} {s['max_absolute_percent']:16.3f}")
    lines += ["", "Multipole residuals versus Fig.6", "-------------------------------",
        "Statistics use 401 uniform k samples in .04<=k<=.17 h/Mpc, within",
        "digitized coverage. P0 values are conditional on zero stochastic terms.",
        "halo    model       median P0 [%] median P2 [%] max |P2| [%] prior median P2 [%]"]
    for halo, models in record["comparisons"].items():
        for model, terms in models.items():
            p0, p2 = (terms[f"P{ell}"]["0.17"]["native"] for ell in (0, 2))
            prior = record["previous_comparisons"][halo][model]["P2"]["0.17"]["native"]["median_percent"]
            lines.append(f"{halo:7} {model:11} {p0['median_percent']:10.2f} {p2['median_percent']:13.2f} {p2['max_absolute_percent']:12.2f} {prior:19.2f}")
    lines += ["", "The full JSON also reports RMS/absolute residuals and the extended",
        "k<=.25 interval, with no extrapolation beyond the digitized coverage.",
        "The separate f(k)-IR reconstruction is checked against native multipoles",
        "before changing the IR rate. It is saved and compared separately, without",
        "altering the primary native results above.", "",
        "Interpretation: the Omega_m=.30 growth curves are much closer to Fig.3.",
        "The combined cosmology/counterterm diagnostic modestly improves median",
        "P2 residuals relative to the original run, while increasing the P0 deficits.",
        "It does not recover the published multipoles with the fixed biases, ctilde",
        "and zero stochastic terms. A consistent CLASS regeneration changes the",
        "spectrum's shape as well as its amplitude; changing only the growth rate",
        "while retaining the original cosmology's P(k) is a different experiment.", "",
        "Reference curves are raster estimates from supplied arXiv:2506.09304v3,",
        "Figs.3 and 6, by Morales-Navarrete & Cervantes-Cota (CC BY 4.0). Nuisance",
        "numbers come from arXiv:2012.05077v2 Table 1. Pixel calibration and source",
        "PDF hashes are copied into published/. These are not author numerical tables.", "",
        "Reproduce", "---------",
        "python3 examples/diagnose_symmetron_om030.py --class-binary /path/to/class", "",
        "Add --check-numerics to rerun the 600/800-point integration and denser",
        "CLASS input checks. Their measured changes are stored in diagnostic.json.", "",
        "diagnostic.json: complete parameters, metrics, checksums and prior metrics.",
        "class/: CLASS inputs, resolved parameters, logs and spectra at z=0 and .5.",
        "halos1/, halos2/: all four native output tables and f(k)-IR diagnostic.",
        "growth_diagnostic.{png,svg}: all model growth rates versus Fig.3.",
        "multipoles_diagnostic.{png,svg}: P0/P2 overlays versus Fig.6.",
        "multipole_residuals.{png,svg}: new and previous residuals versus Fig.6.",
        "published_curve_residuals.csv and growth_residuals.csv: underlying values."]
    if "numerical_checks" in record:
        lines += ["", "Numerical stability in .04<=k<=.17 h/Mpc", "---------------------------------------"]
        checks = record["numerical_checks"]["results"]
        for label in ("nquad600_vs800", "dense_CLASS_vs_default"):
            maximum = max(value for halo in checks.values() for model in halo.values() for value in model[label].values())
            lines.append(f"{label}: max P0/P2 change = {maximum:.4f}%.")
    (out/"diagnostic_report.txt").write_text("\n".join(lines)+"\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--class-binary", type=Path, required=True)
    parser.add_argument("--baseline", type=Path, default=paper.PROJECT/"Output_Symmetron_paper_z05")
    parser.add_argument("--output", type=Path, default=paper.PROJECT/"Output_Symmetron_Om030_direct_alpha_z05")
    parser.add_argument("--check-numerics", action="store_true", help="Also compare 600/800 loop points and denser CLASS sampling")
    args = parser.parse_args()
    out, baseline = args.output.resolve(), args.baseline.resolve()
    if out == baseline or baseline in out.parents or out in baseline.parents:
        parser.error("Use separate, non-nested output and baseline directories")
    out.mkdir(parents=True, exist_ok=True)
    old = json.loads((baseline/"paper_comparison.json").read_text())
    baseline_hash = digest(baseline/"paper_comparison.json")
    published = out/"published"
    published.mkdir(exist_ok=True)
    for name in ("figure3_growth_z05.csv", "figure6_absolute.csv", "digitization.json"):
        shutil.copy2(baseline/"published"/name, published/name)
    source = paper.generate_class(args.class_binary, out, "diagnostic", {
        "omega_cdm": (.30-paper.COSMOLOGY["Omega_b"])*paper.COSMOLOGY["h"]**2})
    k, pk = np.loadtxt(source, unpack=True)
    k0, pk0 = np.loadtxt(out/"class/diagnostic_z1_pk.dat", unpack=True)
    s0, sz = sigma8(k0, pk0), sigma8(k, pk)
    np.testing.assert_allclose(s0, .848, rtol=2e-6)
    resolved = (out/"class/diagnostic_parameters.ini").read_text()
    As = float(re.search(r"^A_s\s*=\s*([0-9.eE+-]+)", resolved, re.M)[1])
    common = {**old["common_parameters"], "Om": .30, "Nk": 301, "nquadSteps": 800, "eps": 1e-9}
    record = dict(description="Requested Omega_m=.30, table c_l directly as alpha_i diagnostic",
        cosmology={**paper.COSMOLOGY, "Om": .30}, common_parameters=common,
        eft_convention="alpha0=c0, alpha2=c2, alpha4=c4; no Legendre conversion",
        nuisance_table=paper.TABLE1, gravity=paper.GRAVITY, input=str(source), input_sha256=digest(source),
        class_binary=str(args.class_binary.resolve()), class_binary_sha256=digest(args.class_binary),
        class_As=As, class_sigma8_z0=s0, class_sigma8_z05=sz,
        baseline=str(baseline), baseline_metadata_sha256=baseline_hash,
        previous_cosmology=old["cosmology"], previous_comparisons=old["comparisons"],
        stochastic_assumption="All stochastic terms zero; no nuisance refitting",
        digitization=json.loads((published/"digitization.json").read_text()),
        results={}, growth={}, comparisons={})
    ko, po = np.loadtxt(old["input"], unpack=True)
    q = np.array([.02, .05, .10, .15, .20, .25])
    ratio = np.exp(CubicSpline(np.log(k), np.log(pk))(np.log(q))-
                   CubicSpline(np.log(ko), np.log(po))(np.log(q)))
    record["CLASS_spectrum_change_from_baseline"] = [dict(k=float(x), change_percent=float(100*(r-1))) for x, r in zip(q, ratio)]
    rows = paper.read_rows(published/"figure6_absolute.csv")
    growth_rows = paper.read_rows(published/"figure3_growth_z05.csv")
    results, previous, residuals, growth_residuals = {}, {}, [], []
    for halo, profiles in paper.TABLE1.items():
        results[halo] = {}; previous[halo] = {}; record["results"][halo] = {}; record["comparisons"][halo] = {}
        for model, gravity in paper.GRAVITY.items():
            par = parameters(profiles["LCDM" if model == "LCDM" else "F6"])
            result = paper.fkpt2.compute(k, pk, parameters={**common, **par, **gravity})
            constants = paper.native_constants(source, {**common, **par, **gravity})
            reconstructed, _ = paper.reconstruct(result, par, constants=constants)
            error = float(np.max(np.abs(reconstructed[:, 1:]-result.multipoles[:, 1:])/np.abs(result.multipoles[:, 1:2])))
            if error > 2e-5:
                raise AssertionError(f"RSD reconstruction failed: {halo} {model} {error}")
            changed, _ = paper.reconstruct(result, par, rate="fk", constants=constants)
            changed[:, 1:] += result.multipoles[:, 1:]-reconstructed[:, 1:]
            folder = out/halo/model
            folder.mkdir(parents=True, exist_ok=True)
            for name in ("linear", "kfunctions", "kfunctions_nw", "multipoles"):
                np.savetxt(folder/f"{name}.txt", getattr(result, name), fmt="%.15e", header=" ".join(paper.fkpt2.column_names(name)))
            np.savetxt(folder/"multipoles_fk_IR.txt", changed, header="k P0 P2 P4")
            results[halo][model] = result
            previous[halo][model] = {name: np.loadtxt(baseline/halo/model/f"{name}.txt") for name in ("linear", "multipoles")}
            keep = (changed[:, 0] >= .04)&(changed[:, 0] <= .25)
            record["results"][halo][model] = dict(parameters=par, f0=result.f0, sigma8_z05=result.sigma8,
                constants=constants, reconstruction_error_relative_to_P0=error,
                max_fk_IR_change_percent=float(np.max(np.abs(changed[keep, 1:3]/result.multipoles[keep, 1:3]-1))*100))
            metrics, values = measure(result, changed, rows, halo, model)
            record["comparisons"][halo][model] = metrics
            residuals.extend(values)
            print(halo, model, {ell: round(v["0.17"]["native"]["median_percent"], 4) for ell, v in metrics.items()}, flush=True)
    for model, result in results["halos1"].items():
        x, y = paper.series(growth_rows, dict(model=model), "f")
        keep = (x >= .02)&(x <= .2)
        x, y = x[keep], y[keep]
        pred = np.interp(np.log(x), np.log(result.linear[:, 0]), result.linear[:, 2])
        prior = previous["halos1"][model]["linear"]
        prev = np.interp(np.log(x), np.log(prior[:, 0]), prior[:, 2])
        record["growth"][model] = dict(f0=result.f0, plotted_f0=record["digitization"]["growth_baseline_f"],
            actual_k_range=[float(x[0]), float(x[-1])], points=len(x),
            diagnostic=paper.stats(100*(pred/y-1)), previous=paper.stats(100*(prev/y-1)))
        for q, ref, new, before in zip(x, y, pred, prev):
            growth_residuals.append(dict(model=model, k=float(q), paper_f=float(ref), diagnostic_f=float(new), previous_f=float(before)))
    for name, values in (("published_curve_residuals.csv", residuals), ("growth_residuals.csv", growth_residuals)):
        with (out/name).open("w") as file:
            writer = csv.DictWriter(file, fieldnames=list(values[0])); writer.writeheader(); writer.writerows(values)
    if args.check_numerics:
        record["numerical_checks"] = numerical_checks(args.class_binary, out, record, results)
    plot(results, previous, rows, growth_rows, out)
    (out/"diagnostic.json").write_text(json.dumps(record, indent=2)+"\n")
    write_report(record, out)
    assert digest(baseline/"paper_comparison.json") == baseline_hash
    print("CLASS A_s", As, "sigma8(z=0)", s0, "sigma8(z=.5)", sz, flush=True)
    print(json.dumps(record["growth"], indent=2))


if __name__ == "__main__":
    main()

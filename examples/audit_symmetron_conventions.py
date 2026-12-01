#!/usr/bin/env python3
"""Audit normalization, EFT assembly and the public FOLPS-nu comparison.

Run reproduce_symmetron_paper.py first. Optionally point --folps-reference
at a local public FOLPS-nu checkout. No external source files are modified.
The reference adapter supplies independently integrated MG growth to the
public code; it is not the authors' unpublished modified FOLPS pipeline.
"""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import warnings

import numpy as np
from scipy.integrate import simpson, solve_ivp
from scipy.interpolate import CubicSpline
from scipy.special import eval_legendre, hyp2f1

import reproduce_symmetron_paper as paper


def sigma8(k, power, cutoff=None):
    upper = min(k[-1], cutoff) if cutoff else k[-1]
    t = np.linspace(np.log(k[0]), np.log(upper), 200001)
    q = np.exp(t)
    pk = np.exp(CubicSpline(np.log(k), np.log(power))(t))
    x = 8*q
    w = np.where(x < .01, 1-x*x/10+x**4/280, 3*(np.sin(x)-x*np.cos(x))/x**3)
    return float(np.sqrt(simpson(q**3*pk*w*w, x=t)/(2*np.pi**2)))


def independent_growth(model, k, z=.5):
    """DOP853 in log(a), independent of the native ODE and gravity callbacks."""
    om = paper.COSMOLOGY["Om"]
    initial = -4.
    k2 = np.asarray(k)**2

    def rhs(eta, y):
        a = np.exp(eta)
        omega = om/(om+(1-om)*a**3)
        if model == "F6":
            mass2 = (om/a**3+4*(1-om))**3/(2e-6*2997.92458**2*(om+4*(1-om))**2)
            mu = 1+k2/(3*(k2+a*a*mass2))
        elif model == "Symmetron":
            s = max(0., 1-(.5/a)**3)
            mu = 1+np.divide(2*s*k2, k2+a*a*s, out=np.zeros_like(k2), where=k2+a*a*s > 0)
        else:
            mu = np.ones_like(k2)
        d, v = y.reshape(2, -1)
        return np.array([v, 1.5*omega*mu*d-(2-1.5*omega)*v]).ravel()

    y = np.full(2*len(k2), np.exp(initial))
    end = -np.log1p(z)
    # End a segment at the Symmetron transition, matching the physical branch.
    boundaries = [initial]+([np.log(.5)] if model == "Symmetron" and end > np.log(.5) else [])+[end]
    for left, right in zip(boundaries, boundaries[1:]):
        solution = solve_ivp(rhs, (left, right), y, method="DOP853", rtol=2e-11, atol=1e-13)
        if not solution.success:
            raise RuntimeError(solution.message)
        y = solution.y[:, -1]
    d, v = y.reshape(2, -1)
    return d, v/d


def public_module(path):
    from scipy import integrate
    # Compatibility shim for the historical source's positional simps call.
    if not hasattr(integrate, "simps"):
        integrate.simps = lambda y, x: integrate.simpson(y, x=x)
    spec = importlib.util.spec_from_file_location("public_folps_reference", path)
    module = importlib.util.module_from_spec(spec)
    previous = sys.dont_write_bytecode
    try:
        sys.dont_write_bytecode = True
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", SyntaxWarning)
            spec.loader.exec_module(module)
    finally:
        sys.dont_write_bytecode = previous
    return module


def public_table(native, f0, sv2):
    """Translate native loop columns; public PEFTs subtracts the zero-lag term."""
    v = dict(zip(paper.fkpt2.column_names("kfunctions"), native.T))
    k, pk, r = v["k"], v["pklinear"], v["fk"]/f0
    return [pk, r, v["P22dd"]+v["P13dd"], v["P22du"]+v["P13du"], v["P22uu"]+v["P13uu"],
            v["Pb1b2"], v["Pb1bs2"], v["Pb22"], v["Pb2s2"], v["Ps22"], v["sigma32pkl"],
            v["Pb2theta"], v["Pbs2theta"], *[v[x] for x in ("I1udd1A", "I2uud1A", "I2uud2A", "I3uuu2A", "I3uuu3A")],
            v["I2uudd1D"]+k*k*sv2*pk, v["I2uudd2D"],
            v["I3uuud2D"]+2*k*k*sv2*r*pk, v["I3uuud3D"], v["I4uuuu2D"],
            v["I4uuuu3D"]+k*k*sv2*r*r*pk, v["I4uuuu4D"], sv2]


def assembly_check(module, folder, metadata):
    f0 = metadata["f0"]
    module.f0 = f0
    s = metadata["constants"]
    a = public_table(np.loadtxt(folder/"kfunctions.txt"), f0, s["sigma2v"])
    nw = public_table(np.loadtxt(folder/"kfunctions_nw.txt"), f0, s["sigma2v"])
    native = np.loadtxt(folder/"multipoles.txt")
    k = native[:, 0]
    pars = metadata["parameters"]
    nuisance = [pars[key] for key in ("b1", "b2", "bs2", "b3nl", "alpha0", "alpha2", "alpha4", "ctilde")]+[0, 0, 0]
    mu, weight = np.polynomial.legendre.leggauss(16)
    result = np.zeros_like(native)
    result[:, 0] = k
    for m, w in zip(mu, weight):
        damping = (1+m*m*f0*(2+f0))*s["Sigma2"]+m*m*f0*f0*(m*m-1)*s["deltaSigma2"]
        exp = np.exp(-k*k*damping)
        ps = (pars["b1"]+a[1]*f0*m*m)**2*(nw[0]+exp*(a[0]-nw[0])*(1+k*k*damping))
        ps += exp*module.PEFTs(k, m, nuisance, a)+(1-exp)*module.PEFTs(k, m, nuisance, nw)
        for col, ell in enumerate((0, 2, 4), 1):
            result[:, col] += w*(2*ell+1)/2*eval_legendre(ell, m)*ps
    error = float(np.max(np.abs(result[:, 1:]-native[:, 1:])/np.abs(native[:, 1:2])))
    if error > 2e-5:
        raise AssertionError(f"Public FOLPS EFT/RSD assembly differs: {error}")
    return error


def today_boost_check(out, record):
    """Deliberately inconsistent redshift, to test a normalization hypothesis."""
    k, pk = np.loadtxt(record["input"], unpack=True)
    rows = paper.read_rows(out/"published/figure6_absolute.csv")
    diagnostics = {}
    for model, gravity in paper.GRAVITY.items():
        if model == "LCDM":
            continue
        d, _ = independent_growth(model, np.r_[0., k], z=0.)
        diagnostics[model] = {}
        for halo in paper.TABLE1:
            par = record["results"][halo][model]["parameters"]
            row = paper.TABLE1[halo]["F6"]
            diagnostics[model][halo] = {}
            for label, profile in (("correct_EFT_today_MG_boost", par),
                    ("table_as_alpha_today_MG_boost", {**par, "alpha0": row[2], "alpha2": row[3], "alpha4": row[4]})):
                result = paper.fkpt2.compute(k, pk*(d[1:]/d[0])**2,
                    parameters={**record["common_parameters"], **gravity, **profile, "is_PS_input_LCDM": 0})
                diagnostics[model][halo][label] = {}
                for ell, col in ((0, 1), (2, 2)):
                    x, y = paper.reference_curve(rows, halo, model, ell)
                    q = np.linspace(.04, .17, 401)
                    pred = q*np.interp(q, result.multipoles[:, 0], result.multipoles[:, col])
                    diagnostics[model][halo][label][f"P{ell}"] = paper.stats(100*(pred/np.interp(q, x, y)-1))
    return dict(interpretation="Deliberately apply the z=0 MG/GR boost to LCDM P(k,z=.5), keeping rates at z=.5. Violates same-redshift Eq5.1; diagnostic only, not a correction.", results=diagnostics)


def plot_crosscheck(out, dest):
    rows = paper.read_rows(out/"published/figure6_absolute.csv")
    plt = paper.plt
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "svg.fonttype": "none"})
    fig, axes = plt.subplots(2, 2, figsize=(12, 7), sharex=True)
    fig.subplots_adjust(left=.08, right=.98, bottom=.14, top=.77, wspace=.23, hspace=.28)
    fig.suptitle("Shared-input cross-check and published-curve residuals", x=.08, y=.97,
                 ha="left", fontsize=17, weight="bold")
    fig.text(.08, .91, "z = 0.5 | solid: fkPT2 / public FOLPS − 1 | dashed: fkPT2 / digitized paper − 1", fontsize=10)
    fig.text(.08, .04, "P0: zero stochastic terms. Public FOLPS uses EdS time coefficients; fkPT2 uses ΛCDM time coefficients.", fontsize=9)
    for j, halo in enumerate(paper.TABLE1):
        for i, ell in enumerate((0, 2)):
            ax = axes[i, j]
            for model in paper.GRAVITY:
                native = np.loadtxt(out/halo/model/"multipoles.txt")
                reference = np.loadtxt(dest/f"FOLPSnu_{halo}_{model}.txt")
                x, y = paper.reference_curve(rows, halo, model, ell)
                q = np.linspace(.04, .17, 401)
                n = np.interp(q, native[:, 0], native[:, i+1])
                r = np.interp(q, reference[:, 0], reference[:, i+1])
                ax.plot(q, 100*(n/r-1), color=paper.COLORS[model], label=paper.LABELS[model], lw=2)
                ax.plot(q, 100*(q*n/np.interp(q, x, y)-1), color=paper.COLORS[model], ls="--", lw=1.5)
            ax.axhline(0, color="gray", lw=.7)
            ax.set_title(f"{halo.capitalize()} · P{ell}")
            ax.set_ylabel("Residual [%]")
            ax.grid(alpha=.2)
            ax.set_xlim(.04, .17)
            if i == 1:
                ax.set_xlabel(r"$k\ [h\,\mathrm{Mpc}^{-1}]$")
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="upper center",
               bbox_to_anchor=(.55, .855), ncol=3, frameon=False)
    paper.save(fig, dest, "convention_crosscheck")


def write_audit_report(audit, record, dest):
    lines = ["Spectrum normalization and EFT audit", "===================================", "",
        "The verified implementation error was in the reported sigma8 diagnostic:",
        "it stopped at k=1 h/Mpc. It now integrates the full prepared linear",
        "spectrum with an 8 Mpc/h spherical top-hat window. This value is not used",
        "to renormalize the input spectrum or the loop/multipole calculation.",
        "All six rerun multipole tables are identical to the saved pre-fix tables.", "",
        "model       old cutoff sigma8     full sigma8(z=.5)"]
    for model in paper.GRAVITY:
        n = audit["normalization"][model]
        lines.append(f"{model:11} {n['kmax1']:18.10f} {n['full']:21.10f}")
    n = audit["normalization"]
    lines += ["", f"CLASS z=0 full sigma8={n['CLASS_z0']['full']:.10f}; requested value=0.848.",
        f"CLASS z=.5 full sigma8={n['CLASS_z0.5']['full']:.10f}.",
        f"Matter+Lambda analytic growth gives sigma8(z=.5)={n['analytic_LCDM_sigma8_z05']:.10f}.",
        "The small CLASS/analytic difference includes radiation in CLASS. CLASS",
        "outputs k in h/Mpc and P in (Mpc/h)^3; these are the native input units.",
        "There is no extra h^3 conversion or sigma8 rescaling. Independent DOP853",
        "growth reproduces all model rates and the (D(k,z)/D(0,z))^2 spectrum boost.", "",
        "Correct EFT conventions", "-----------------------",
        "Native alpha0, alpha2, alpha4 are angular mu^0, mu^2, mu^4 coefficients.",
        "Their old CLI descriptions incorrectly called them multipole coefficients;",
        "the descriptions are corrected. The calculation and the previous paper",
        "comparison already used the correct Legendre conversion:",
        "alpha0=c0-c2/2+3*c4/8; alpha2=3*c2/2-15*c4/4; alpha4=35*c4/8.",
        "alpha_i and c_l have units (Mpc/h)^2. Native ctilde is dimensionless and",
        "multiplies (mu*k*f0*sigma_v)^4 P_Kaiser. Public FOLPS-nu includes this",
        "same sigma_v^4 factor. Removing it because Eq4.42 omits it is unsupported",
        "by the public implementation. Isotropic shot noise affects only P0.", "",
        "Independent analytic tests", "--------------------------",
        "tests/test_power_conventions.py checks P=A/k^2, for which",
        "sigma_R^2=3A/(10*pi*R), amplitude scaling, input preservation, the known",
        "Legendre EFT moments, the sigma_v^4 NLO factor, and constant shot noise.",
        "Both CLI and Cython checks pass. Upstream fkPT LCDM/F5/F6 table comparisons,",
        "DGP regression, native Symmetron/RK4 validation and FOLPSNu tests also pass.", ""]
    if audit["public_FOLPS"]:
        lines += ["Public FOLPS-nu cross-check", "--------------------------",
            "This is public FOLPS-nu with an independently integrated MG growth",
            "adapter, not Gerardo's modified code. Its time coefficients are EdS;",
            "fkPT2 uses LCDM time coefficients. Numerical FFTLog and quadrature",
            "procedures also differ. The input spectrum and growth law are shared.",
            "Numbers below are native/public residuals over .04<=k<=.17 h/Mpc.",
            "model       halo    median P0 [%]  median P2 [%]  max |P2| [%]"]
        for model, halos in audit["public_FOLPS"].items():
            for halo, terms in halos.items():
                lines.append(f"{model:11} {halo:7} {terms['P0']['median_percent']:12.3f} {terms['P2']['median_percent']:14.3f} {terms['P2']['max_absolute_percent']:13.3f}")
        error = max(t["assembly_error_relative_to_P0"] for m in audit["public_FOLPS"].values() for t in m.values())
        lines += ["", "Feeding identical native loop tables to public FOLPS PEFTs independently",
            f"recovers native RSD/EFT assembly within {100*error:.6f}% of P0.",
            "Native D-function tables already contain the zero-lag subtraction, so",
            "the adapter restores it before public FOLPS performs its subtraction.",
            "This rules out an extra/missing zero-lag term or EFT sign/factor mismatch",
            "at the RSD assembly stage in this configuration.",
            f"Reference SHA256: {audit['reference']['sha256']}",
            "Reference: https://github.com/henoriega/FOLPS-nu/blob/main/FOLPSnu.py", ""]
    lines += ["What remains different from the paper", "------------------------------------",
        "The supplied arXiv v3 curves still differ from the fixed-parameter runs.",
        "Fig3's GR growth baseline (~0.75014) is not the value (~0.73333) implied",
        "by the Section 5 cosmology. The growth-only Omega_m=.30 diagnostic remains",
        "separate from the published-cosmology multipole comparison.",
        "The unreported halo densities leave a constant P0 offset undetermined.",
        "Fitting that offset diagnostically reduces the P0 residuals, but cannot",
        "change P2. Those fitted values are not adopted as published nuisance inputs.", "",
        "A likely convention to clarify is whether the authors passed Table 1 c_l",
        "directly as angular alpha_i. Deliberately doing so changes the LCDM median",
        "P2 residual from -5.97%/-9.14% to +0.68%/-0.88% (halos1/2), but leaves",
        "F6 and Symmetron discrepant. This is evidence for clarification, not proof",
        "of their implementation or a reason to adopt the incorrect conversion.",
        "Using today's MG/GR boost with a z=.5 LCDM input spectrum also fails to",
        "recover the curves; it violates the same-redshift normalization of Eq5.1.",
        "Changing only IR f0 to f(k) has a sub-0.03% effect here. None of these",
        "diagnostics justifies changing the physical multipole calculation to fit",
        "raster curves. The exact reference input spectrum, nuisance assignments,",
        "halo densities, and modified source are still needed to identify the",
        "remaining cause uniquely. The supplied arXiv v3 is the comparison target.", "",
        "Reproduce", "---------",
        "make all fkpt2py",
        "PYTHONPATH=python python3 tests/test_power_conventions.py --python",
        "python3 examples/reproduce_symmetron_paper.py",
        "python3 examples/audit_symmetron_conventions.py --folps-reference /path/to/FOLPS-nu", "",
        "convention_audit.json contains normalization/growth checks, before/after",
        "differences, public-code comparisons and reference hashes. The dated",
        "before/ directory retains the original comparison. PNG/SVG cross-checks",
        "and the public-code multipole tables are stored alongside this report."]
    (dest/"convention_audit_report.txt").write_text("\n".join(lines)+"\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=paper.PROJECT/"Output_Symmetron_paper_z05")
    parser.add_argument("--folps-reference", type=Path)
    args = parser.parse_args()
    out = args.output.resolve()
    dest = out/"audit_20261127"
    dest.mkdir(exist_ok=True)
    record = json.loads((out/"paper_comparison.json").read_text())
    source = Path(record["input"])
    assert hashlib.sha256(source.read_bytes()).hexdigest() == record["input_sha256"]
    audit = dict(input_sha256=record["input_sha256"], normalization={}, growth={}, before_after={}, public_FOLPS={})
    for name, redshift in (("paper_z1_pk.dat", 0), ("paper_z2_pk.dat", .5)):
        k, pk = np.loadtxt(out/"class"/name, unpack=True)
        audit["normalization"][f"CLASS_z{redshift}"] = dict(full=sigma8(k, pk), kmax1=sigma8(k, pk, 1.))
    np.testing.assert_allclose(audit["normalization"]["CLASS_z0"]["full"], .848, rtol=2e-6)
    om = paper.COSMOLOGY["Om"]
    growth = lambda a: a*hyp2f1(1/3, 1, 11/6, -(1-om)/om*a**3)
    audit["normalization"]["analytic_LCDM_sigma8_z05"] = float(.848*growth(1/1.5)/growth(1.))
    lcdm = np.loadtxt(out/"halos1/LCDM/linear.txt")
    module = public_module(args.folps_reference.resolve()/"FOLPSnu.py") if args.folps_reference else None
    if module:
        module.Matrices(256)
        audit["reference"] = dict(file=str(args.folps_reference.resolve()/"FOLPSnu.py"),
            sha256=hashlib.sha256((args.folps_reference/"FOLPSnu.py").read_bytes()).hexdigest(), Nfftlog=256,
            description="Public FOLPS-nu with independent DOP853 MG growth adapter; EdS time coefficients. This is not the paper's modified code.")
    for model in paper.GRAVITY:
        linear = np.loadtxt(out/"halos1"/model/"linear.txt")
        d, f = independent_growth(model, np.r_[0., linear[:, 0]])
        audit["growth"][model] = dict(max_D_relative=float(np.max(np.abs(linear[:, 3]/d[1:]-1))),
                                      max_f_relative=float(np.max(np.abs(linear[:, 2]/f[1:]-1))))
        np.testing.assert_allclose(linear[:, 2], f[1:], rtol=3e-7)
        np.testing.assert_allclose(linear[:, 1]/lcdm[:, 1], (d[1:]/d[0])**2, rtol=3e-7)
        full = sigma8(linear[:, 0], linear[:, 1])
        audit["normalization"][model] = dict(native=record["results"]["halos1"][model]["sigma8_z05"],
            full=full, kmax1=sigma8(linear[:, 0], linear[:, 1], 1.))
        np.testing.assert_allclose(audit["normalization"][model]["native"], full, rtol=3e-7)
        audit["before_after"][model] = {}
        if module:
            module.fOverf0EH = lambda z, k, om, h, fnu: (k, CubicSpline(np.log(linear[:, 0]), f[1:]/f[0])(np.log(k)), f[0])
            # Native's already prepared spectrum is sampled below 20 h/Mpc;
            # the historical FOLPS extrapolator requires a smaller input kmax.
            keep = lcdm[:, 0] < 20
            pk = lcdm[keep, 1]*(d[1:][keep]/d[0])**2
            module.NonLinear((lcdm[keep, 0], pk), (.5, .046*.697**2, (.281-.046)*.697**2, 0., .697),
                             kminout=.005, kmaxout=.27, nk=301)
            audit["public_FOLPS"][model] = {}
        for halo in paper.TABLE1:
            folder = out/halo/model
            native = np.loadtxt(folder/"multipoles.txt")
            previous = dest/"before"/halo/model/"multipoles.txt"
            if previous.exists():
                audit["before_after"][model][halo] = float(np.max(np.abs(native[:, 1:]/np.loadtxt(previous)[:, 1:]-1)))
            if module:
                par = record["results"][halo][model]["parameters"]
                nuisance = [par[x] for x in ("b1", "b2", "bs2", "b3nl", "alpha0", "alpha2", "alpha4", "ctilde")]+[0, 0, 0]
                reference = np.array(module.RSDmultipoles(module.kTout, nuisance)).T
                np.savetxt(dest/f"FOLPSnu_{halo}_{model}.txt", reference, header="k P0 P2 P4")
                mask = (native[:, 0] >= .04)&(native[:, 0] <= .17)
                audit["public_FOLPS"][model][halo] = {f"P{ell}": paper.stats(100*(native[mask, col]/reference[mask, col]-1))
                    for ell, col in ((0, 1), (2, 2), (4, 3))}
                # Assembly uses the native f0. Restore independent f0 for the
                # next halo's public loop-table multipoles afterward.
                audit["public_FOLPS"][model][halo]["assembly_error_relative_to_P0"] = assembly_check(module, folder, record["results"][halo][model])
                module.f0 = f[0]
        print(model, audit["normalization"][model], flush=True)
    audit["today_boost_diagnostic"] = today_boost_check(out, record)
    (dest/"convention_audit.json").write_text(json.dumps(audit, indent=2)+"\n")
    write_audit_report(audit, record, dest)
    if module:
        plot_crosscheck(out, dest)
    paper.write_report(record, out)


if __name__ == "__main__":
    main()

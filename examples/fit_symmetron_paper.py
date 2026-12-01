#!/usr/bin/env python3
"""Fit fixed-bias EFT and constant shot noise at Omega_m=.30.

Uses native affine response templates, not a nonlinear nuisance optimizer.
Fits all five parameters separately and with F6/Symmetron sharing them
within each halo bin. Raster pixel errors set weights, not a likelihood.
Both unrestricted and nonnegative-angular-power solutions are retained.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from scipy.optimize import LinearConstraint, linprog, minimize
from scipy.special import eval_legendre

import reproduce_symmetron_paper as paper

NAMES = ("c0", "c2", "c4", "ctilde", "Pshot")
ANGULAR_NAMES = ("alpha0", "alpha2", "alpha4", "ctilde", "pshotp")
SCALES = np.array([30., 30., 30., .5, 1000.])  # Units/conditioning, not priors.
TRANSFORM = np.eye(5)
TRANSFORM[:3, :3] = [[1, -.5, 3/8], [0, 3/2, -15/4], [0, 0, 35/8]]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def native_parameters(case, theta):
    return {**case["fixed"], **dict(zip(ANGULAR_NAMES, TRANSFORM@theta)), "alpha0shot": 1., "alpha2shot": 0.}


def interpolate(k, values, q):
    flat = values.reshape(len(k), -1)
    return np.column_stack([np.interp(q, k, v) for v in flat.T]).reshape((len(q),)+values.shape[1:])


def build_case(source, record, halo, model, rows, kmin, kmax, points):
    k, pk = np.loadtxt(source, unpack=True)
    meta = record["results"][halo][model]
    fixed = {**record["common_parameters"], **meta["parameters"], **record["gravity"][model]}
    fixed.update(alpha0=0., alpha2=0., alpha4=0., ctilde=0., pshotp=0., alpha0shot=1., alpha2shot=0.)
    result = paper.fkpt2.compute(k, pk, parameters=fixed)
    base = result.multipoles
    angular_basis = []
    for name, step in zip(ANGULAR_NAMES, (100., 100., 100., 1., 1000.)):
        varied = paper.fkpt2.compute(k, pk, parameters={**fixed, name: step})
        angular_basis.append((varied.multipoles[:, 1:]-base[:, 1:])/step)
    # Use Legendre coefficients internally to expose the weak c4 direction;
    # this is an invertible parameter change when all coefficients are free.
    basis = np.stack(angular_basis, axis=-1)@TRANSFORM
    blocks, target, zero, weights, layout = [], [], [], [], []
    for ell, col in ((0, 0), (2, 1)):
        x, y = paper.reference_curve(rows, halo, model, ell)
        q = np.linspace(max(kmin, x[0]), min(kmax, x[-1]), points)
        obs = np.interp(q, x, y)
        error = np.median([float(r["kP_pixel_error"]) for r in rows
                           if r["halo"] == halo and r["model"] == model and int(r["ell"]) == ell])
        blocks.append(q[:, None]*interpolate(base[:, 0], basis[:, col, :], q))
        zero.append(q*interpolate(base[:, 0], base[:, col+1], q))
        target.append(obs)
        weights.append(np.full(len(q), error))
        layout.append(dict(ell=ell, k=q, reference=obs, pixel_error=error))
    case = dict(halo=halo, model=model, fixed=fixed, result=result, base=base, basis=basis,
                A=np.vstack(blocks), y=np.concatenate(target), zero=np.concatenate(zero),
                error=np.concatenate(weights), layout=layout, constants=meta["constants"],
                reference_c4=meta["parameters"]["alpha4"]*8/35)
    # Denser angular validation grid than the fitted multipole sampling.
    q = np.linspace(kmin, kmax, 129)
    mu = np.linspace(0., 1., 129)
    angular, _ = paper.reconstruct(result, fixed, constants=meta["constants"], angular_mu=mu)
    angular0 = interpolate(base[:, 0], angular[:, 1:], q)
    ktable = dict(zip(paper.fkpt2.column_names("kfunctions"), result.kfunctions.T))
    nwtable = dict(zip(paper.fkpt2.column_names("kfunctions"), result.kfunctions_nw.T))
    qq = base[:, 0, None]; u = mu[None, :]**2; f0 = result.f0
    s = meta["constants"]
    damping = (1+u*f0*(2+f0))*s["Sigma2"]+u*f0*f0*(u-1)*s["deltaSigma2"]
    exp = np.exp(-qq*qq*damping)
    mixed = exp*ktable["pklinear"][:, None]+(1-exp)*nwtable["pklinear"][:, None]
    eft = qq*qq*mixed
    nuisance_angular = [eft*eval_legendre(ell, mu)[None, :] for ell in (0, 2, 4)]
    nuisance_angular += [(qq*f0)**4*s["sigma2v"]**2*(fixed["b1"]+u*ktable["fk"][:, None])**2*mixed*u*u,
                        np.ones_like(mixed)]
    angular_matrix = interpolate(base[:, 0], np.stack(nuisance_angular, axis=-1), q)
    case.update(angular_k=q, mu=mu, angular_zero=angular0,
                angular_A=angular_matrix, angular_norm=interpolate(base[:, 0], base[:, 1], q)[:, None])
    return case


def solve(cases, positive=False, fixed_c4=None):
    matrix = np.vstack([c["A"]/c["error"][:, None] for c in cases])
    target = np.concatenate([(c["y"]-c["zero"])/c["error"] for c in cases])
    theta0 = np.zeros(5)
    free = np.array([0, 1, 3, 4] if fixed_c4 is not None else range(5))
    if fixed_c4 is not None:
        theta0[2] = fixed_c4
    A = matrix[:, free]*SCALES[free]
    b = target-matrix@theta0
    z, _, rank, singular = np.linalg.lstsq(A, b, rcond=1e-10)
    shot = int(np.flatnonzero(free == 4)[0])
    if z[shot] < 0:
        chosen = np.arange(len(free)) != shot
        z[:] = 0
        z[chosen] = np.linalg.lstsq(A[:, chosen], b, rcond=1e-10)[0]
    status = "linear least squares; Pshot >= 0"
    if positive:
        G = np.vstack([(c["angular_A"]/c["angular_norm"][:, :, None]).reshape(-1, 5) for c in cases])
        h = np.concatenate([(c["angular_zero"]/c["angular_norm"]).ravel() for c in cases])
        lower = -h-G@theta0
        C = G[:, free]*SCALES[free]
        # Convex quadratic program. Start from a feasible pure-shot offset.
        start = np.zeros(len(free))
        start[shot] = max(1., float(np.max(lower/C[:, shot]))+1.)
        bounds = [(0., None) if i == shot else (None, None) for i in range(len(free))]
        norm = len(b)
        objective = lambda v: float(np.sum((A@v-b)**2)/(2*norm))
        jacobian = lambda v: A.T@(A@v-b)/norm
        solution = minimize(objective, start, jac=jacobian, method="SLSQP", bounds=bounds,
            constraints=LinearConstraint(C, lower, np.inf), options={"ftol": 1e-10, "maxiter": 1500})
        violation = float(np.min(C@solution.x-lower))
        if not solution.success or violation < -2e-7:
            raise RuntimeError(f"Constrained fit failed: {solution.message}; min constraint={violation}")
        z = solution.x
        status = f"SLSQP convex quadratic fit: {solution.message}"
    theta = theta0.copy()
    theta[free] += z*SCALES[free]
    residual = matrix@theta-target
    # Exact synthetic recovery in the fitted subspace, independent of pixels.
    check = np.array([2., -3., 1., .1, 800.])
    known = matrix[:, free]@check[free]
    recovered = np.linalg.lstsq(matrix[:, free]*SCALES[free], known, rcond=1e-10)[0]*SCALES[free]
    np.testing.assert_allclose(recovered, check[free], rtol=2e-7, atol=2e-7)
    best_maximum = minimax(cases, positive, fixed_c4)
    return dict(theta=theta, native_parameters=dict(zip(ANGULAR_NAMES, TRANSFORM@theta)),
                legendre_parameters=dict(zip(NAMES, theta)), weighted_rms_pixels=float(np.sqrt(np.mean(residual**2))),
                weighted_sum_squares=float(residual@residual), sample_count_not_independent=len(target), free_parameters=len(free),
                scaled_singular_values=singular, scaled_condition_number=float(singular[0]/singular[-1]),
                rank=int(rank), status=status, positive=positive, fixed_c4=fixed_c4,
                minimax_fractional_fit=best_maximum)


def minimax(cases, positive, fixed_c4):
    """Global LP bound on the best worst fractional error, without weights."""
    theta0 = np.zeros(5)
    free = np.array([0, 1, 3, 4] if fixed_c4 is not None else range(5))
    if fixed_c4 is not None:
        theta0[2] = fixed_c4
    matrix = np.vstack([c["A"]/c["y"][:, None] for c in cases])
    target = np.concatenate([(c["y"]-c["zero"])/c["y"] for c in cases])-matrix@theta0
    A = matrix[:, free]*SCALES[free]
    inequality = [np.column_stack((A, -np.ones(len(target)))),
                  np.column_stack((-A, -np.ones(len(target))))]
    upper = [target, -target]
    if positive:
        G = np.vstack([(c["angular_A"]/c["angular_norm"][:, :, None]).reshape(-1, 5) for c in cases])
        h = np.concatenate([(c["angular_zero"]/c["angular_norm"]).ravel() for c in cases])+G@theta0
        inequality.append(np.column_stack((-G[:, free]*SCALES[free], np.zeros(len(h)))))
        upper.append(h)
    bounds = [(0, None) if index == 4 else (None, None) for index in free]+[(0, None)]
    objective = np.r_[np.zeros(len(free)), 1.]
    solution = linprog(objective, A_ub=np.vstack(inequality), b_ub=np.concatenate(upper),
                       bounds=bounds, method="highs")
    if not solution.success:
        raise RuntimeError(f"Minimax fit failed: {solution.message}")
    theta = theta0.copy()
    theta[free] += solution.x[:-1]*SCALES[free]
    worst = float(np.max(np.abs(matrix@theta-np.concatenate([(c["y"]-c["zero"])/c["y"] for c in cases]))))
    np.testing.assert_allclose(worst, solution.fun, rtol=3e-5, atol=2e-7)
    return dict(theta=theta, native_parameters=dict(zip(ANGULAR_NAMES, TRANSFORM@theta)),
                minimum_maximum_error_percent=100*worst, status=solution.message)


def evaluate(case, fit, lower, upper):
    theta = fit["theta"]
    table = case["base"].copy()
    table[:, 1:] += case["basis"]@theta
    metrics = {}
    for item in case["layout"]:
        ell = item["ell"]; q = item["k"]; col = 1 if ell == 0 else 2
        pred = q*interpolate(table[:, 0], table[:, col], q)
        residual = 100*(pred/item["reference"]-1)
        metrics[f"P{ell}"] = {**paper.stats(residual),
            "rms_kP": float(np.sqrt(np.mean((pred-item["reference"])**2))),
            "rms_pixels": float(np.sqrt(np.mean(((pred-item["reference"])/item["pixel_error"])**2)))}
    angular = case["angular_zero"]+case["angular_A"]@theta
    norm = case["angular_norm"]
    clustering_ct = case["angular_A"][:, :, :4]@theta[:4]
    metrics["angular_power_check"] = dict(minimum=float(np.min(angular)),
        minimum_relative_to_base_P0=float(np.min(angular/norm)), fraction_negative=float(np.mean(angular < -1e-7*norm)),
        max_counterterm_relative_to_base_P0=float(np.max(np.abs(clustering_ct/norm))))
    keep = (table[:, 0] >= lower)&(table[:, 0] <= upper)
    metrics["max_abs_P4_over_P0"] = float(np.max(np.abs(table[keep, 3]/table[keep, 1])))
    return table, metrics


def serializable(value):
    if isinstance(value, np.ndarray): return value.tolist()
    if isinstance(value, np.generic): return value.item()
    if isinstance(value, dict): return {k: serializable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)): return [serializable(v) for v in value]
    return value


def plot(cases, fits, out, kmin, kmax):
    plt = paper.plt
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "svg.fonttype": "none"})
    for policy in ("unrestricted", "nonnegative_power", "fixed_c4_control"):
        fig, axes = plt.subplots(2, 2, figsize=(12, 7.5), sharex=True)
        fig.subplots_adjust(left=.08, right=.98, bottom=.13, top=.79, hspace=.29, wspace=.23)
        name = {"unrestricted": "Unrestricted EFT fit", "nonnegative_power": "EFT fit with nonnegative angular power",
                "fixed_c4_control": "Control fit: c4 fixed, nonnegative angular power"}[policy]
        fig.suptitle(name+": separate versus shared F6/Symmetron", x=.08, y=.97, ha="left", fontsize=15, weight="bold")
        fig.text(.08, .915, f"Ωm = 0.30, z = 0.5 | biases and gravity fixed | fitted range: {kmin:.2f} ≤ k ≤ {kmax:.2f} h/Mpc", fontsize=10)
        fig.text(.08, .87, "Solid: separate fits | dashed: one common EFT + shot vector for F6/Symmetron", fontsize=9)
        for j, halo in enumerate(paper.TABLE1):
            for i, ell in enumerate((0, 2)):
                ax = axes[i, j]
                for model in paper.GRAVITY:
                    c = cases[halo][model]; item = c["layout"][i]; q = item["k"]
                    own = fits[policy][halo]["separate"][model]
                    table, _ = evaluate(c, own, kmin, kmax)
                    pred = q*interpolate(table[:, 0], table[:, i+1], q)
                    ax.plot(q, 100*(pred/item["reference"]-1), color=paper.COLORS[model], lw=1.8, label=paper.LABELS[model])
                    if model != "LCDM":
                        table, _ = evaluate(c, fits[policy][halo]["shared"], kmin, kmax)
                        pred = q*interpolate(table[:, 0], table[:, i+1], q)
                        ax.plot(q, 100*(pred/item["reference"]-1), color=paper.COLORS[model], ls="--", lw=1.8)
                ax.axhline(0, color="gray", lw=.7); ax.grid(alpha=.2)
                ax.set_title(f"{halo.capitalize()} · P{ell}"); ax.set_ylabel("(fit / paper − 1) [%]")
                ax.set_xlim(kmin, kmax)
                if i == 1: ax.set_xlabel(r"$k\ [h\,\mathrm{Mpc}^{-1}]$")
        fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="upper center", bbox_to_anchor=(.55, .85), ncol=3, frameon=False)
        note = "Four fitted parameters; c4 held at the preceding diagnostic value." if policy == "fixed_c4_control" else "All five nuisance parameters are fitted."
        fig.text(.08, .04, "Weights: raster reading errors, not a covariance. "+note, fontsize=9)
        fig.text(.08, .015, "Reference: Morales-Navarrete & Cervantes-Cota, arXiv:2506.09304v3, Fig. 6 (CC BY 4.0); raster estimates.", fontsize=8)
        paper.save(fig, out, f"{policy}_fit_residuals")


def report(data, out):
    lines = ["Fixed-bias EFT and shot-noise fits at Omega_m=0.30", "================================================", "",
        "Fitted parameters: alpha0, alpha2, alpha4, ctilde, constant Pshot.",
        "Units: alpha_i and c_l in (Mpc/h)^2, ctilde dimensionless (including the",
        "native sigma_v^4 factor), Pshot in (Mpc/h)^3.",
        "Biases, cosmology, growth, gravity and the native f0 IR prescription stay fixed.",
        "Pshot is nonnegative. Internally, an invertible Legendre basis c0/c2/c4",
        "is used for numerical conditioning; this does not restrict any alpha_i.",
        f"Fit range: {data['fit_range']}; {data['samples_per_multipole']} uniform samples per multipole.",
        "All curves come from the previously regenerated CLASS spectrum at Omega_m=.30.",
        "F6 and Symmetron already have identical fixed biases within each halo bin.",
        "Their joint fit shares all four EFT coefficients and Pshot within that bin.",
        "LCDM is fitted separately. No parameters are shared across halo bins.", "",
        "Weights are the 1.5-pixel vertical reading errors in the extracted kP0/kP2",
        "figures. Raster errors and interpolation are correlated; these fits do not",
        "provide a likelihood, p-value, parameter confidence intervals or a simulation",
        "validation. Weighted RMS is reported in units of the pixel reading estimate.", "",
        "Two fits are retained. Unrestricted fits impose only Pshot>=0. Nonnegative",
        "power fits additionally require P(k,mu)>=0 on a dense grid inside the fitted",
        "interval. This is a necessary consistency check, not an EFT validity guarantee.",
        "The unmeasured hexadecapole leaves a weak c4 direction, sensed here only",
        "through anisotropic IR resummation. Large cancelling angular coefficients",
        "and sensitivity of their values must not be read as physical measurements.", ""]
    lines += ["A fixed-c4 control holds the unmeasured Legendre c4 at the value implied",
        "by the preceding direct-alpha diagnostic, and fits c0,c2,ctilde,Pshot.",
        "This is an explicitly labelled stability assumption, not a fifth measured",
        "constraint or a replacement for the all-five-parameter fits.", ""]
    lines += ["Result", "------",
        "Separate fits substantially reduce the monopole residual, but leave several",
        "percent quadrupole shape errors. A common F6/Symmetron vector is worse.",
        "Even the unrestricted minimax fit cannot reproduce all sampled P0/P2 values",
        "at one-percent accuracy with the fixed biases, growth and input spectrum.",
        "This is a deterministic curve-matching result, not a statistical rejection",
        "of parameter sharing without an observational/theory covariance.",
        "A constant shot term cannot change P2. Leading EFT terms scale as k^2 P_L",
        "and the NLO term as k^4 P_Kaiser, so they cannot independently rescale the",
        "large-scale linear quadrupole while bias and growth are fixed.",
        "Unrestricted solutions use very large cancelling counterterms and can give",
        "negative angular power. The nonnegative-power solutions also use large",
        "corrections; positivity alone does not make them physical EFT measurements.", ""]
    for policy, halos in data["fits"].items():
        lines += [policy, "-"*len(policy), "halo    model       fit       RMS P0[%] RMS P2[%] max |P2|[%] neg angular fraction"]
        for halo, groups in halos.items():
            for mode in ("separate", "shared"):
                names = paper.GRAVITY if mode == "separate" else ("F6", "Symmetron")
                for model in names:
                    fit = groups[mode][model] if mode == "separate" else groups[mode]
                    m = fit["metrics"][model]
                    lines.append(f"{halo:7} {model:11} {mode:9} {m['P0']['rms_percent']:9.3f} {m['P2']['rms_percent']:9.3f} {m['P2']['max_absolute_percent']:12.3f} {m['angular_power_check']['fraction_negative']:20.4f}")
            lines += ["", f"{halo}: fitted alpha0 alpha2 alpha4 ctilde Pshot"]
            for model, fit in groups["separate"].items():
                lines.append(f"{model:11} "+" ".join(f"{fit['native_parameters'][n]:14.6g}" for n in ANGULAR_NAMES))
            lines.append("shared      "+" ".join(f"{groups['shared']['native_parameters'][n]:14.6g}" for n in ANGULAR_NAMES))
            lines += ["Minimum achievable worst fractional error [%], from a separate minimax LP:",
                "  "+"; ".join(f"{m}: {f['minimax_fractional_fit']['minimum_maximum_error_percent']:.3f}" for m, f in groups["separate"].items())+
                f"; shared F6/Symmetron: {groups['shared']['minimax_fractional_fit']['minimum_maximum_error_percent']:.3f}",
                "This is a deterministic accuracy bound for the sampled curves, not a confidence level."]
            lines.append("")
    lines += ["Native validation", "-----------------",
        "Response templates are computed directly with fkPT2. Every fitted parameter",
        "vector is rerun natively and checked against the affine prediction. Synthetic",
        "coefficient recovery checks the linear algebra. The angular reconstruction",
        "uses the same saved loop tables and independently assembled EFT response.", "",
        "Results", "-------",
        "fit_results.json: all fits, rank/conditioning, residual metrics, angular checks,",
        "source checksum and validation errors. fitted_parameters.csv: native parameter",
        "values. curves.csv: reference, separate and shared predictions. Per-fit native",
        "multipole tables include the unmeasured P4; the residual figures show P0/P2.", "",
        "Reference: Morales-Navarrete & Cervantes-Cota, arXiv:2506.09304v3 Fig.6,",
        "CC BY 4.0, digitized from the supplied PDF. Fixed biases were taken from",
        "arXiv:2012.05077v2 Table 1 as in the preceding diagnostic.", "",
        "Run: python3 examples/fit_symmetron_paper.py"]
    measurements = [m for halos in data["fits"].values() for group in halos.values()
                    for fit in [*group["separate"].values(), group["shared"]] for m in fit["metrics"].values()]
    if all("max_IR_rate_change_P0_P2_percent_at_fixed_fit" in m for m in measurements):
        change = max(m["max_IR_rate_change_P0_P2_percent_at_fixed_fit"] for m in measurements)
        lines += ["", f"Changing only the IR rate to f(k) at the fitted vectors changes P0/P2 by at most {change:.4f}% in the fit interval.",
                  "This is a fixed-parameter sensitivity check; the reported fits use native f0 IR damping."]
    if "range_sensitivity" in data:
        extended = data["range_sensitivity"]
        lines += ["", "Fit-range sensitivity", "---------------------",
                  f"Separate refit interval: {extended['fit_range']} h/Mpc; this extends beyond the primary interval."]
        for halo, value in extended["nonnegative_shared_minimax_worst_percent"].items():
            lines.append(f"{halo}: common F6/Symmetron minimax worst residual = {value:.3f}%.")
        lines += ["The counterterm values change substantially with the fitted range.",
                  f"Full extended-fit results: {extended['directory']}"]
    (out/"fit_report.txt").write_text("\n".join(lines)+"\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-directory", type=Path, default=paper.PROJECT/"Output_Symmetron_Om030_direct_alpha_z05")
    parser.add_argument("--output", type=Path, default=paper.PROJECT/"Output_Symmetron_EFT_fits_Om030_z05")
    parser.add_argument("--kmin-fit", type=float, default=.04)
    parser.add_argument("--kmax-fit", type=float, default=.17)
    parser.add_argument("--samples", type=int, default=65)
    args = parser.parse_args()
    source_dir, out = args.input_directory.resolve(), args.output.resolve()
    if source_dir == out or source_dir in out.parents or out in source_dir.parents:
        parser.error("Use distinct, non-nested input and output directories")
    record_path = source_dir/"diagnostic.json"
    record = json.loads(record_path.read_text())
    if record["common_parameters"]["Om"] != .30 or not .005 <= args.kmin_fit < args.kmax_fit <= .27:
        parser.error("Requires Omega_m=.30 and fit interval within [.005,.27]")
    source = Path(record["input"])
    assert digest(source) == record["input_sha256"]
    out.mkdir(parents=True, exist_ok=True)
    rows = paper.read_rows(source_dir/"published/figure6_absolute.csv")
    cases = {}; fits = {name: {} for name in ("unrestricted", "nonnegative_power", "fixed_c4_control")}
    data = dict(cosmology=record["cosmology"], gravity=record["gravity"],
        source_directory=str(source_dir), source_metadata_sha256=digest(record_path), input_sha256=digest(source),
        fit_range=[args.kmin_fit, args.kmax_fit], samples_per_multipole=args.samples,
        parameter_scales_not_priors=SCALES, fixed_biases={}, fits=fits)
    k, pk = np.loadtxt(source, unpack=True)
    for halo in paper.TABLE1:
        cases[halo] = {}; data["fixed_biases"][halo] = {}
        for model in paper.GRAVITY:
            c = build_case(source, record, halo, model, rows, args.kmin_fit, args.kmax_fit, args.samples)
            cases[halo][model] = c
            data["fixed_biases"][halo][model] = {x: c["fixed"][x] for x in ("b1", "b2", "bs2", "b3nl")}
        for policy in fits:
            positive = policy != "unrestricted"
            fits[policy][halo] = dict(separate={}, shared=None)
            work = []
            for model, c in cases[halo].items():
                fit = solve([c], positive, c["reference_c4"] if policy == "fixed_c4_control" else None)
                fits[policy][halo]["separate"][model] = fit
                work.append((f"separate_{model}", fit, [c]))
            shared = solve([cases[halo][m] for m in ("F6", "Symmetron")], positive,
                           cases[halo]["F6"]["reference_c4"] if policy == "fixed_c4_control" else None)
            fits[policy][halo]["shared"] = shared
            work.append(("shared", shared, [cases[halo][m] for m in ("F6", "Symmetron")]))
            for name, fit, group in work:
                fit["metrics"] = {}; fit["native_validation_relative_to_P0"] = {}
                for c in group:
                    table, metrics = evaluate(c, fit, args.kmin_fit, args.kmax_fit)
                    native = paper.fkpt2.compute(k, pk, parameters=native_parameters(c, fit["theta"]))
                    np.testing.assert_array_equal(native.linear, c["result"].linear)
                    np.testing.assert_array_equal(native.kfunctions, c["result"].kfunctions)
                    error = float(np.max(np.abs(native.multipoles[:, 1:]-table[:, 1:])/np.abs(c["base"][:, 1:2])))
                    if error > 2e-7:
                        raise AssertionError(f"Affine native validation failed: {halo} {name} {c['model']} {error}")
                    fit["metrics"][c["model"]] = metrics
                    fit["native_validation_relative_to_P0"][c["model"]] = error
                    reconstructed, _ = paper.reconstruct(c["result"], native_parameters(c, fit["theta"]), constants=c["constants"])
                    fk_ir, _ = paper.reconstruct(c["result"], native_parameters(c, fit["theta"]), constants=c["constants"], rate="fk")
                    keep = (table[:, 0] >= args.kmin_fit)&(table[:, 0] <= args.kmax_fit)
                    metrics["reconstructed_native_error_relative_to_P0"] = float(np.max(
                        np.abs(reconstructed[keep, 1:]-native.multipoles[keep, 1:])/np.abs(c["base"][keep, 1:2])))
                    metrics["max_IR_rate_change_P0_P2_percent_at_fixed_fit"] = float(np.max(
                        np.abs(fk_ir[keep, 1:3]/reconstructed[keep, 1:3]-1))*100)
                    optimum = fit["minimax_fractional_fit"]
                    mm_table, mm_metrics = evaluate(c, optimum, args.kmin_fit, args.kmax_fit)
                    optimum.setdefault("metrics", {})[c["model"]] = mm_metrics
                    mm_native = paper.fkpt2.compute(k, pk, parameters=native_parameters(c, optimum["theta"]))
                    np.testing.assert_array_equal(mm_native.linear, c["result"].linear)
                    mm_error = float(np.max(np.abs(mm_native.multipoles[:, 1:]-mm_table[:, 1:])/np.abs(c["base"][:, 1:2])))
                    if mm_error > 2e-7:
                        raise AssertionError(f"Minimax native validation failed: {mm_error}")
                    optimum.setdefault("native_validation_relative_to_P0", {})[c["model"]] = mm_error
                    folder = out/policy/halo/name; folder.mkdir(parents=True, exist_ok=True)
                    np.savetxt(folder/f"{c['model']}_multipoles.txt", native.multipoles, fmt="%.15e", header="k P0 P2 P4")
                    np.savetxt(folder/f"{c['model']}_minimax_multipoles.txt", mm_native.multipoles, fmt="%.15e", header="k P0 P2 P4")
                print(policy, halo, name, "pixels RMS", fit["weighted_rms_pixels"], "parameters", fit["native_parameters"], flush=True)
    plot(cases, fits, out, args.kmin_fit, args.kmax_fit)
    data = serializable(data)
    (out/"fit_results.json").write_text(json.dumps(data, indent=2)+"\n")
    report(data, out)
    parameters_csv, curves = [], []
    for policy, halos in fits.items():
        for halo, groups in halos.items():
            for name, fit in [*groups["separate"].items(), ("shared_F6_Symmetron", groups["shared"])]:
                parameters_csv.append(dict(policy=policy, halo=halo, fit=name, **fit["native_parameters"]))
            for model, c in cases[halo].items():
                own, _ = evaluate(c, groups["separate"][model], args.kmin_fit, args.kmax_fit)
                joint, _ = evaluate(c, groups["shared"], args.kmin_fit, args.kmax_fit)
                for i, item in enumerate(c["layout"]):
                    for q, ref in zip(item["k"], item["reference"]):
                        curves.append(dict(policy=policy, halo=halo, model=model, ell=item["ell"], k=q, paper_kP=ref,
                            separate_kP=q*np.interp(q, own[:, 0], own[:, i+1]),
                            shared_kP=q*np.interp(q, joint[:, 0], joint[:, i+1]) if model != "LCDM" else ""))
    for filename, values in (("fitted_parameters.csv", parameters_csv), ("curves.csv", curves)):
        with (out/filename).open("w") as file:
            writer = csv.DictWriter(file, fieldnames=list(values[0])); writer.writeheader(); writer.writerows(values)
    assert digest(record_path) == data["source_metadata_sha256"]


if __name__ == "__main__":
    main()

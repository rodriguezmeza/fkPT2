#!/usr/bin/env python3
"""Audit the z=0.5 results in arXiv:2506.09304v3 against fkPT2.

First generate CLASS P(k) for the cosmology in COSMOLOGY (sigma8 is today),
and run digitize_symmetron_paper.py. This script keeps all listed nuisance
parameters fixed. A zero, explicitly recorded stochastic contribution is
used because neither supplied paper tabulates the halo number densities.
The f(k)-IR diagnostic is an independent reconstruction from fkPT2's output
loop tables, checked against native f0-IR multipoles before comparison.
"""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "python"))
os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "fkpt2-matplotlib"))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.special import eval_legendre, spherical_jn

import fkpt2

COSMOLOGY = dict(Om=0.281, Omega_b=0.046, h=0.697, n_s=0.971, sigma8_today=0.848)
# Aviles et al., arXiv:2012.05077v2, Table 1. Entries are c_l, not alpha_i.
TABLE1 = {
    "halos1": {"LCDM": [1.475, .49, -28.1, -35.3, -3.2, -.48],
               "F6": [1.415, .91, -31.0, -26.6, -2.2, -.41]},
    "halos2": {"LCDM": [1.655, -1.0, -4.3, -45.5, -6.3, -.50],
               "F6": [1.616, .26, -27.4, -32.2, -4.5, -.46]},
}
GRAVITY = {"LCDM": dict(model="LCDM"), "F6": dict(model="HS", fR0=1e-6),
           "Symmetron": dict(model="Symmetron", modelOptions="beta0=1,m0=1,a_ssb=0.5")}
COLORS = {"LCDM": "#374151", "F6": "#d55e00", "Symmetron": "#0072b2"}
LABELS = {"LCDM": "ΛCDM", "F6": "F6", "Symmetron": "Symmetron"}


def nuisance(row):
    b1, b2, c0, c2, c4, ctilde = row
    # mu^2 = L0/3 + 2 L2/3; mu^4 = L0/5 + 4 L2/7 + 8 L4/35.
    return dict(b1=b1, b2=b2, bs2=-4*(b1-1)/7, b3nl=32*(b1-1)/315,
                alpha0=c0-c2/2+3*c4/8, alpha2=3*c2/2-15*c4/4,
                alpha4=35*c4/8, ctilde=ctilde)


def quadrature_intervals(grid, cutoff=None):
    edges = grid if cutoff is None else np.r_[grid[grid < cutoff], cutoff]
    nodes, weights = np.polynomial.legendre.leggauss(16)
    middle = (edges[1:]+edges[:-1])/2
    half = np.diff(edges)/2
    return (middle[:, None]+half[:, None]*nodes).ravel(), (half[:, None]*weights).ravel()


def sigma_constants(result, bao=104.0, ir_cutoff=.4):
    linear = result.linear
    pk = CubicSpline(linear[:, 0], linear[:, 1], bc_type="natural")
    nw = CubicSpline(linear[:, 0], linear[:, 4], bc_type="natural")
    f = CubicSpline(linear[:, 0], linear[:, 2], bc_type="natural")
    p, weights = quadrature_intervals(linear[:, 0])
    sigma_v = np.sum(weights*pk(p)*(f(p)/result.f0)**2)/(6*np.pi**2)
    p, weights = quadrature_intervals(linear[:, 0], ir_cutoff)
    s = np.sum(weights*nw(p)*(1-spherical_jn(0, bao*p)+2*spherical_jn(2, bao*p)))/(6*np.pi**2)
    ds = np.sum(weights*nw(p)*spherical_jn(2, bao*p))/(2*np.pi**2)
    return dict(sigma2v=float(sigma_v), Sigma2=float(s), deltaSigma2=float(ds))


def reconstruct(result, parameters, rate="f0", bao=104.0, constants=None, angular_mu=None,
                ir_cutoff=.4, ir_compensation="kaiser", ir_scale=1.):
    """Assemble source/rsd.c from saved loops, optionally changing the IR rate.

    With angular_mu, return columns k, P(k,mu[0]), ... instead of multipoles.
    Stochastic parameters default to zero amplitude and a unit constant term.
    The standard one-loop compensation includes the Kaiser factor. The
    printed_eq444 and none choices are explicitly nonstandard audit controls.
    """
    if rate not in ("f0", "fk") or ir_compensation not in ("kaiser", "printed_eq444", "none"):
        raise ValueError("Unknown IR growth-rate or compensation convention")
    if not np.isfinite([bao, ir_cutoff, ir_scale]).all() or bao <= 0 or ir_cutoff <= 0 or ir_scale < 0:
        raise ValueError("Require positive BAO scale/cutoff and nonnegative damping scale")
    mu, weight = np.polynomial.legendre.leggauss(16)
    if angular_mu is not None:
        mu = np.asarray(angular_mu, dtype=float)
        if mu.ndim != 1 or not len(mu) or not np.isfinite(mu).all() or np.any(np.abs(mu) > 1):
            raise ValueError("angular_mu must be a nonempty 1D array within [-1, 1]")
    mu = mu[None, :]; u = mu**2
    names = fkpt2.column_names("kfunctions")
    v = {name: result.kfunctions[:, i, None] for i, name in enumerate(names)}
    vn = {name: result.kfunctions_nw[:, i, None] for i, name in enumerate(names)}
    s = sigma_constants(result, bao, ir_cutoff) if constants is None else dict(constants)
    if constants is not None and (bao != 104.0 or ir_cutoff != .4):
        old, new = sigma_constants(result, 104., .4), sigma_constants(result, bao, ir_cutoff)
        for key in ("Sigma2", "deltaSigma2"):
            s[key] *= new[key]/old[key]
    for key in ("Sigma2", "deltaSigma2"): s[key] *= ir_scale
    b, b2, bs, b3 = (parameters[key] for key in ("b1", "b2", "bs2", "b3nl"))
    f0 = result.f0; k = v["k"]; fk = v["fk"]

    def loop(t):
        dd = b*b*(t["P22dd"]+t["P13dd"]) + 2*b*b2*t["Pb1b2"] + 2*b*bs*t["Pb1bs2"]
        dd += b2*b2*t["Pb22"]+bs*bs*t["Ps22"]+2*b2*bs*t["Pb2s2"]+2*b*b3*t["sigma32pkl"]
        dt = b*(t["P22du"]+t["P13du"])+b2*t["Pb2theta"]+bs*t["Pbs2theta"]+b3*fk/f0*t["sigma32pkl"]
        tt = t["P22uu"]+t["P13uu"]
        a = b*b*f0*t["I1udd1A"]*u + b*f0*f0*(t["I2uud1A"]*u+t["I2uud2A"]*u*u)
        a += f0**3*(t["I3uuu2A"]*u*u+t["I3uuu3A"]*u**3)
        d = b*b*f0*f0*(t["I2uudd1D"]*u+t["I2uudd2D"]*u*u)
        d += b*f0**3*(t["I3uuud2D"]*u*u+t["I3uuud3D"]*u**3)
        d += f0**4*(t["I4uuuu2D"]*u*u+t["I4uuuu3D"]*u**3+t["I4uuuu4D"]*u**4)
        kaiser = (b+u*fk)**2*t["pklinear"]
        nlo = parameters["ctilde"]*(mu*k*f0)**4*s["sigma2v"]**2*kaiser
        eft = (parameters["alpha0"]+parameters["alpha2"]*u+parameters["alpha4"]*u*u)*k*k*t["pklinear"]
        return dd+2*u*f0*dt+u*u*f0*f0*tt+a+d+nlo+eft

    irf = fk if rate == "fk" else f0
    damping = (1+u*irf*(2+irf))*s["Sigma2"]+u*irf**2*(u-1)*s["deltaSigma2"]
    exp = np.exp(-k*k*damping)
    kaiser = (b+fk*u)**2
    power = kaiser*(vn["pklinear"]+exp*(v["pklinear"]-vn["pklinear"]))
    compensation = exp*(v["pklinear"]-vn["pklinear"])*k*k*damping
    if ir_compensation == "kaiser": power += kaiser*compensation
    elif ir_compensation == "printed_eq444": power += compensation
    power += exp*loop(v)+(1-exp)*loop(vn)
    power += parameters.get("pshotp", parameters.get("PshotP", 0.))*(
        parameters.get("alpha0shot", 1.)+parameters.get("alpha2shot", 0.)*k*k*u)
    if angular_mu is not None:
        return np.column_stack((v["k"][:, 0], power)), s
    multipoles = np.column_stack([v["k"][:, 0]] + [
        np.sum(power*weight*eval_legendre(ell, mu)*(2*ell+1)/2, axis=1) for ell in (0, 2, 4)])
    return multipoles, s


def read_rows(path):
    with path.open() as file:
        return list(csv.DictReader(file))


def series(rows, filters, value):
    chosen = [row for row in rows if all(str(row[key]) == str(val) for key, val in filters.items())]
    chosen.sort(key=lambda row: float(row["k"]))
    return np.array([float(row["k"]) for row in chosen]), np.array([float(row[value]) for row in chosen])


def reference_curve(rows, halo, model, ell):
    x, y = series(rows, dict(halo=halo, model=model, ell=ell), "kP")
    return x, y


def stats(a):
    return dict(median_percent=float(np.median(a)), median_absolute_percent=float(np.median(np.abs(a))),
                max_absolute_percent=float(np.max(np.abs(a))), rms_percent=float(np.sqrt(np.mean(a*a))))


def native_constants(source, parameters):
    # Use the solver's own Romberg integrals rather than mistaking a small
    # quadrature difference for an IR-convention effect. These constants do
    # not depend on the output Nk or the radial loop nquadSteps.
    with tempfile.TemporaryDirectory(prefix="fkpt2-paper-constants-") as directory:
        options={**parameters,"fnamePS":str(source),"verbose":1,"rootDir":directory,
                 "Nk":4,"nquadSteps":36}
        process=subprocess.run([str(PROJECT/"fkpt2"),*(f"{key}={value}" for key,value in options.items())],
                               capture_output=True,text=True,check=True)
    pattern=r"s2v\s*=\s*([0-9.eE+-]+),\s*Sigma2\s*=\s*([0-9.eE+-]+),\s*deltaSigma2\s*=\s*([0-9.eE+-]+)"
    match=re.search(pattern,process.stdout)
    if match is None:raise ValueError("Missing native sigma constants")
    return dict(zip(("sigma2v","Sigma2","deltaSigma2"),map(float,match.groups())))


def generate_class(binary, out, root_name="paper", extra_settings=None):
    directory = out / "class"
    directory.mkdir(parents=True, exist_ok=True)
    settings = {
        "h": COSMOLOGY["h"],
        "omega_b": COSMOLOGY["Omega_b"]*COSMOLOGY["h"]**2,
        "omega_cdm": (COSMOLOGY["Om"]-COSMOLOGY["Omega_b"])*COSMOLOGY["h"]**2,
        "sigma8": COSMOLOGY["sigma8_today"], "n_s": COSMOLOGY["n_s"],
        "N_ncdm": 0, "N_ur": 3.046, "Omega_k": 0,
        "output": "mPk", "non_linear": "none", "z_pk": "0,0.5",
        "P_k_max_h/Mpc": 20., "root": directory / root_name,
        "overwrite_root": "yes", "write_background": "yes",
        "headers": "yes", "write_parameters": "yes",
    }
    settings.update(extra_settings or {})
    ini = directory / f"{root_name}.ini"
    ini.write_text("".join(f"{key} = {value}\n" for key, value in settings.items()))
    with (directory / f"{root_name}_run.log").open("w") as log:
        subprocess.run([str(binary.resolve()), str(ini)], stdout=log,
                       stderr=subprocess.STDOUT, check=True)
    return directory / f"{root_name}_z2_pk.dat"


def write_report(record, out):
    lines = [
        "fkPT2 comparison with arXiv:2506.09304v3 at z=0.5",
        "=================================================", "",
        "This is an audit against raster figures in the supplied arXiv v3 PDF,",
        "not a validation against author-supplied numerical tables or simulations.",
        "The published figures are not reproduced at percent accuracy with the",
        "stated Section 5 cosmology and the nuisance-parameter translation below.", "",
        "Inputs and conventions", "----------------------",
        "Omega_m=0.281, Omega_b=0.046, h=0.697, n_s=0.971, sigma8(z=0)=0.848.",
        "CLASS: flat LambdaCDM, N_ncdm=0, N_ur=3.046, default remaining settings;",
        "linear LCDM P(k,z=0.5) is rescaled by the native scale-dependent growth.",
        "The full CLASS input and derived A_s are in class/paper_parameters.ini.",
        f"Input SHA256: {record['input_sha256']}",
        "Symmetron: beta0=1, m0=1, a_ssb=0.5. The addon interprets m0 as an",
        "asymptotic physical mass in h/Mpc; the paper's numerical m0 unit convention",
        "is not established by the figure caption. Fast LCDM time kernels are used;",
        "full nonlinear Symmetron screening vertices are outside this addon.",
        "F6: Hu-Sawicki n=1, |fR0|=1e-6. All six runs use eps=1e-9, Nk=301,",
        f"nquadSteps={record['common_parameters']['nquadSteps']} and a single thread.", "",
        "Nuisance values: Table 1 of arXiv:2012.05077v2, cited as [43] by the",
        "Symmetron paper. Symmetron uses the F6 nuisance values, as specified in",
        "Section 5. No nuisance values were refitted for the primary comparison.",
        "bs2=-4(b1-1)/7; b3nl=32(b1-1)/315.",
        "Table c_l are Legendre multipole coefficients, not angular alpha_i:",
        "alpha0=c0-c2/2+3*c4/8; alpha2=3*c2/2-15*c4/4; alpha4=35*c4/8.",
        "Native ctilde multiplies (mu*k*f0)^4*sigma_v^4*P_Kaiser. The Table 1",
        "numbers are retained in this convention (cf. ref. [43], Eq. 4.54).", "",
        "halo    model       b1      b2       c0      c2      c4     ctilde",
    ]
    for halo, profiles in TABLE1.items():
        for model, values in profiles.items():
            lines.append(f"{halo:7} {model:9} "+" ".join(f"{v:7.3f}" for v in values))
    lines += ["", "P0 is clustering-only: all stochastic terms are set to zero because",
        "neither supplied paper tabulates the halo number densities needed for",
        "Pshot=1/nbar. Its residual is conditional on that choice. A constant",
        "Poisson term cannot change P2. Separate fitted-shot diagnostics are stored",
        "in JSON to quantify this ambiguity; they are not used in the plots.", "",
        "Reference extraction", "--------------------",
        "Fig. 3: middle z=0.5 panel. Fig. 6: upper absolute k*P0 and k*P2 panels.",
        "All three models, including the black dashed LCDM P2, are digitized directly.",
        "Native embedded JPEG images are extracted without PDF resampling. Stroke",
        "centres use colour segmentation and median pixels, calibrated to tick marks.",
        "Estimated reading uncertainty: 1.5 y pixels and 1 x pixel, not a confidence",
        "interval. This corresponds to about 0.00060 in growth and 3.7/4.5 in kP",
        "for halos1/2. Occlusion and interpolation across dashed gaps add uncertainty.",
        "No statistics extrapolate past available reference coverage. Fig. 6 medians",
        "use 401 uniformly spaced k samples in 0.04 <= k <= 0.17 h/Mpc.",
        "Digitization attribution: Morales-Navarrete & Cervantes-Cota,",
        "arXiv:2506.09304v3, Figs. 3 and 6, CC BY 4.0.", "",
        "Growth", "------",
        f"Native LCDM f0={record['growth']['LCDM']['native_f0']:.8f}; Fig. 3 baseline",
        f"is approximately {record['growth']['LCDM']['plotted_f0']:.5f} (+/- about 0.00060).",
        "The cosmology stated for the Section 5 multipoles therefore does not",
        "recover Fig. 3's GR baseline. Section 3 does not separately specify its",
        "background parameters. This is an unresolved reference-input difference,",
        "not evidence that the growth solver should be retuned.", "",
        "model       median |growth residual| [%], stated Omega_m=0.281 / diagnostic 0.30",
    ]
    for model, data in record["growth"].items():
        lines.append(f"{model:11} {data['stated_Om0281']['median_absolute_percent']:8.3f} / "
                     f"{data['diagnostic_Om030']['median_absolute_percent']:8.3f}")
    lines += ["Growth statistics use available digitized points within 0.02 <= k <= 0.2.",
        "Omega_m=0.30 gives f0=0.74922 and brings the Symmetron growth curve within",
        "about 0.5% of the digitized values. This is a background diagnostic only;",
        "it is not an inferred author setting or an alternative Fig. 6 reproduction.", "",
        "Multipoles", "----------",
        "Residual = 100*(fkPT2/published - 1). P0 assumes zero stochastic term.",
        "halo    model       median P0 [%] median P2 [%] max |P2| [%]",
    ]
    for halo, models in record["comparisons"].items():
        for model, terms in models.items():
            a, b = (terms[name]["0.17"]["native"] for name in ("P0", "P2"))
            lines.append(f"{halo:7} {model:11} {a['median_percent']:10.2f} {b['median_percent']:13.2f} {b['max_absolute_percent']:13.2f}")
    lines += ["", "The discrepancy is present in LCDM and F6 as well as Symmetron. It cannot",
        "be assigned uniquely to the new addon from these figures alone.", "",
        "IR and EFT diagnostics", "----------------------",
        "The paper replaces the IR damping rate f0 by f(k). The script reconstructs",
        "native multipoles from the same loop tables, checks agreement to better",
        "than 0.00014% of P0, then changes only that IR rate. The change in P0/P2",
        "is below 0.029% for k<=0.25 h/Mpc. Changing l_BAO from 104 to 105 Mpc/h",
        "adds less than 0.002%. These changes cannot explain the plotted residuals.",
        "The Symmetron paper Eq. 4.42 omits sigma_v^4 while ref. [43] Eq. 4.54,",
        "native fkPT2 and the public FOLPS-nu implementation include it. The",
        "public implementation supports retaining this factor; its omission in the",
        "written equation is not sufficient evidence to remove it from fkPT2.",
        "EFT_convention_diagnostics.json separately quantifies omitting sigma_v^4",
        "and intentionally interpreting table c_l as angular alpha_i. Neither",
        "diagnostic establishes the authors' implementation or reproduces all curves.", "",
        "Numerical stability", "-------------------",
        "Checks below apply to the primary k interval 0.04--0.17 h/Mpc. They are",
        "numerical sensitivity estimates, not model or reference error bars.",
    ]
    for filename in ("quadrature_check.json", "input_sampling_check.json"):
        path = out / filename
        if path.exists():
            data = json.loads(path.read_text())
            if data.get("primary_input_sha256") != record["input_sha256"]:
                continue
            maximum = max(v for h in data["results"].values() for m in h.values() for v in m["0.17"].values())
            lines.append(f"{filename}: maximum P0/P2 change = {maximum:.4f}%.")
    lines += ["", "Reproduction and files", "----------------------",
        "Build the native executable and Cython extension with MODELSYMMETRONON=1.",
        "Install NumPy, SciPy and Matplotlib for the comparison script; install",
        "pypdf, NumPy and Pillow for the digitization script.", "",
        "python3 examples/digitize_symmetron_paper.py",
        "python3 examples/reproduce_symmetron_paper.py --class-binary /absolute/path/to/class",
        "# With an existing input spectrum, omit --class-binary or use --input PATH.", "",
        "python3 examples/check_symmetron_paper.py --class-binary /absolute/path/to/class",
        "# Regenerates the quadrature, input-sampling and EFT-convention checks.", "",
        "python3 examples/audit_symmetron_conventions.py --folps-reference /path/to/FOLPS-nu",
        "# Independently checks growth and normalization, and compares public EFT/loops.", "",
        "paper_comparison.json: complete parameters, statistics and checksums.",
        "published/: extracted figures, calibrated digitized CSVs and provenance.",
        "halos1/ and halos2/: all native output tables and IR diagnostic tables.",
        "paper_growth_audit.{png,svg}: Fig. 3 and the background diagnostic.",
        "paper_multipoles_overlay.{png,svg}: direct Fig. 6 overlays.",
        "paper_multipole_residuals.{png,svg}: residuals; shaded k>0.17 extension.",
        "published_curve_residuals.csv: reference and prediction values at each",
        "digitized sample; selected k values are also in paper_comparison.json.", "",
        "Scope: supplied arXiv v3. The publisher lists a later erratum, DOI",
        "10.1088/1475-7516/2026/09/E01; its contents were not available for this audit.",
        "An exact numerical benchmark requires the author's input P(k), numerical",
        "reference curves or modified FOLPS code, halo number densities, and explicit",
        "m0 and EFT normalization conventions.", "",
        "Sources: https://arxiv.org/abs/2506.09304v3 and https://arxiv.org/abs/2012.05077v2",
    ]
    audit_path = out / "audit_20261127/convention_audit.json"
    if audit_path.exists():
        audit = json.loads(audit_path.read_text())
        if audit.get("input_sha256") == record["input_sha256"]:
            lines += ["", "Follow-up convention audit", "--------------------------",
                "The reported sigma8 diagnostic now integrates the full prepared spectrum.",
                "The previous 1 h/Mpc cutoff biased it low; it did not rescale P(k).",
                "The rerun multipoles are identical to the saved previous comparison.",
                "Native EFT parameter descriptions now identify angular mu powers rather",
                "than Legendre multipoles. The scientific c_l-to-alpha conversion is retained.",
                "See audit_20261127/convention_audit_report.txt for normalization values,",
                "independent growth checks, public FOLPS comparisons and remaining limits."]
    (out / "comparison_report.txt").write_text("\n".join(lines)+"\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=PROJECT / "Output_Symmetron_paper_z05")
    parser.add_argument("--input", type=Path)
    parser.add_argument("--class-binary", type=Path, help="Generate the paper's linear spectrum with a standalone CLASS executable")
    parser.add_argument("--nquad", type=int, default=800)
    args = parser.parse_args()
    out = args.output.resolve(); out.mkdir(parents=True, exist_ok=True)
    if args.input is not None and args.class_binary is not None:
        parser.error("use --input or --class-binary, not both")
    source = (generate_class(args.class_binary, out) if args.class_binary else
              args.input.resolve() if args.input else out / "class/paper_z2_pk.dat")
    k, power = np.loadtxt(source, unpack=True)
    common = dict(Om=.281, h=.697, zout=.5, kmin=.005, kmax=.27, Nk=301,
                  nquadSteps=args.nquad, eps=1e-9, integration_method="rkqs",
                  pshotp=0, alpha0shot=0, alpha2shot=0, is_PS_input_LCDM=1,
                  tauini=-4, screening=1, numberThreads=1)
    record = dict(cosmology=COSMOLOGY, nuisance_table=TABLE1, gravity=GRAVITY,
                  common_parameters=common, input=str(source), input_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
                  stochastic_assumption="Zero clustering-only stochastic contribution; number densities not given in supplied papers",
                  statistic="401 uniformly spaced k samples in each comparison interval, interpolated only within digitized coverage",
                  sources=["arXiv:2506.09304v3 sections 3,5, Fig.3 and Fig.6", "arXiv:2012.05077v2 Table 1"],
                  results={}, growth={}, comparisons={}, selected_k=[])
    results, paper_ir = {}, {}
    for halo, profiles in TABLE1.items():
        results[halo] = {}; paper_ir[halo] = {}; record["results"][halo] = {}
        for model, gravity in GRAVITY.items():
            p = nuisance(profiles["LCDM" if model == "LCDM" else "F6"])
            result = fkpt2.compute(k, power, parameters={**common, **p, **gravity})
            constants=native_constants(source,{**common, **p, **gravity})
            original, sigma = reconstruct(result, p, constants=constants)
            native_error = float(np.max(np.abs(original[:, 1:]-result.multipoles[:, 1:])/np.abs(result.multipoles[:, 1:2])))
            if native_error > 2e-5:
                raise AssertionError(f"RSD reconstruction failed: {halo} {model} relative-to-P0 error={native_error}")
            changed, _ = reconstruct(result, p, rate="fk", constants=constants)
            changed_bao, _ = reconstruct(result, p, rate="fk", bao=105., constants=constants)
            # Anchor both diagnostics to the native result. This cancels the
            # small difference between the two sigma-integral quadratures.
            changed[:, 1:] += result.multipoles[:, 1:] - original[:, 1:]
            changed_bao[:, 1:] += result.multipoles[:, 1:] - original[:, 1:]
            results[halo][model] = result; paper_ir[halo][model] = changed
            directory = out / halo / model; directory.mkdir(parents=True, exist_ok=True)
            for field in ("linear", "kfunctions", "kfunctions_nw", "multipoles"):
                np.savetxt(directory / f"{field}.txt", getattr(result, field), fmt="%.15e",
                           header=" ".join(fkpt2.column_names(field)))
            np.savetxt(directory / "multipoles_fk_IR.txt", changed, header="k P0 P2 P4")
            np.savetxt(directory / "multipoles_fk_IR_bao105.txt", changed_bao, header="k P0 P2 P4")
            keep = result.multipoles[:, 0] <= .25
            ir_change = np.abs(changed[keep, 1:3]/result.multipoles[keep, 1:3]-1)*100
            bao_change = np.abs(changed_bao[keep, 1:3]/changed[keep, 1:3]-1)*100
            record["results"][halo][model] = dict(parameters=p, f0=result.f0, sigma8_z05=result.sigma8,
                    constants=sigma, native_reconstruction_error_relative_to_P0=native_error,
                    max_IR_change_percent=float(np.max(ir_change)), max_BAO104_to105_change_percent=float(np.max(bao_change)))
            print(halo, model, "f0", result.f0, "IR change [%]", np.max(ir_change), flush=True)

    # This is a cosmology diagnostic for growth only, not a nuisance refit or
    # an alternative reproduction of Fig.6 with the wrong input cosmology.
    growth_diagnostic = {}
    for model, gravity in GRAVITY.items():
        growth_diagnostic[model] = fkpt2.compute(k, power, parameters={**common, **gravity,
                                    **nuisance(TABLE1["halos1"]["LCDM"]), "Om": .3, "Nk": 4, "nquadSteps":36})
    published = out / "published"
    growth_rows = read_rows(published / "figure3_growth_z05.csv")
    absolute = read_rows(published / "figure6_absolute.csv")
    digitization = json.loads((published / "digitization.json").read_text())
    record["digitization"] = digitization
    residual_rows = []
    for model, result in results["halos1"].items():
        x, y = series(growth_rows, dict(model=model), "f")
        keep = (x >= .02)&(x <= .2); x=x[keep]; y=y[keep]
        native = np.interp(np.log(x), np.log(result.linear[:, 0]), result.linear[:, 2])
        diagnostic = growth_diagnostic[model]
        alt = np.interp(np.log(x), np.log(diagnostic.linear[:, 0]), diagnostic.linear[:, 2])
        record["growth"][model] = dict(stated_Om0281=stats(100*(native/y-1)), diagnostic_Om030=stats(100*(alt/y-1)),
                                       plotted_f0=digitization["growth_baseline_f"], native_f0=result.f0,
                                       diagnostic_f0=diagnostic.f0)
    for halo in TABLE1:
        record["comparisons"][halo] = {}
        for model, result in results[halo].items():
            record["comparisons"][halo][model] = {}
            for ell, column in ((0, 1), (2, 2)):
                x, y = reference_curve(absolute, halo, model, ell)
                native = x*np.interp(x, result.multipoles[:, 0], result.multipoles[:, column])
                changed = x*np.interp(x, paper_ir[halo][model][:, 0], paper_ir[halo][model][:, column])
                measurements = {"digitized_k_range": [float(x[0]), float(x[-1])]}
                for upper in (.17, .25):
                    grid = np.linspace(max(.04, x[0]), min(upper, x[-1]), 401)
                    obs = np.interp(grid, x, y)
                    pred = grid*np.interp(grid, result.multipoles[:, 0], result.multipoles[:, column])
                    alt = grid*np.interp(grid, paper_ir[halo][model][:, 0], paper_ir[halo][model][:, column])
                    measurements[str(upper)] = dict(actual_k_range=[float(grid[0]), float(grid[-1])],
                            native=stats(100*(pred/obs-1)), fk_IR=stats(100*(alt/obs-1)))
                if ell == 0:
                    grid = np.linspace(max(.04, x[0]), min(.17, x[-1]), 401)
                    obs = np.interp(grid, x, y)
                    pred = grid*np.interp(grid, result.multipoles[:, 0], result.multipoles[:, column])
                    # Diagnostic only: fit the missing constant shot term to
                    # test whether it could explain the monopole discrepancy.
                    shot = float(np.sum(grid*(obs-pred))/np.sum(grid**2))
                    measurements["fitted_shot_diagnostic"] = dict(Pshot=shot,
                         residual=stats(100*((pred+grid*shot)/obs-1)))
                record["comparisons"][halo][model][f"P{ell}"] = measurements
                for xi, yi, ni, ci in zip(x, y, native, changed):
                    residual_rows.append(dict(halo=halo, model=model, ell=ell, k=float(xi), paper_kP=float(yi),
                                              native_kP=float(ni), fk_IR_kP=float(ci)))
            for kval in (.05, .1, .15, .2, .25):
                row = dict(halo=halo, model=model, k=kval)
                for ell, col in ((0, 1), (2, 2)):
                    x, y = reference_curve(absolute, halo, model, ell)
                    obs = float(np.interp(kval, x, y)) if x[0] <= kval <= x[-1] else None
                    pred = kval*float(np.interp(kval, result.multipoles[:, 0], result.multipoles[:, col]))
                    row[f"paper_kP{ell}"]=obs; row[f"native_kP{ell}"]=pred
                    row[f"P{ell}_residual_percent"]=100*(pred/obs-1) if obs is not None else None
                record["selected_k"].append(row)
    with (out / "published_curve_residuals.csv").open("w") as file:
        writer=csv.DictWriter(file,fieldnames=list(residual_rows[0]));writer.writeheader();writer.writerows(residual_rows)
    plot(results, paper_ir, growth_diagnostic, absolute, growth_rows, record, out)
    (out / "paper_comparison.json").write_text(json.dumps(record, indent=2)+"\n")
    write_report(record, out)
    print(json.dumps(record["growth"], indent=2), flush=True)
    for halo, models in record["comparisons"].items():
        for model, terms in models.items():
            print(halo, model, {ell: values["0.17"]["native"]["median_percent"] for ell, values in terms.items()}, flush=True)


def plot(results, alternate, diagnostic, absolute, growth_rows, record, out):
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":10,"axes.labelsize":11,"svg.fonttype":"none"})
    models = ("LCDM", "F6", "Symmetron")
    fig, axes=plt.subplots(2,3,figsize=(13,6.5),sharex=True,gridspec_kw={"height_ratios":[3,1.3]})
    fig.subplots_adjust(top=.79,bottom=.11,left=.07,right=.98,wspace=.25,hspace=.1)
    fig.suptitle("Growth-rate audit: the stated cosmology and published Fig. 3",x=.07,y=.97,ha="left",fontsize=17,weight="bold")
    fig.text(.07,.92,"z = 0.5  |  solid: fkPT2 with Ωm = 0.281  |  dashed: Ωm = 0.30 diagnostic  |  circles: digitized paper",fontsize=10)
    for j, model in enumerate(models):
        result=results["halos1"][model]; alt=diagnostic[model]
        x,y=series(growth_rows,dict(model=model),"f")
        grid=np.geomspace(.02,.25,250)
        native=np.interp(np.log(grid),np.log(result.linear[:,0]),result.linear[:,2])
        changed=np.interp(np.log(grid),np.log(alt.linear[:,0]),alt.linear[:,2])
        axes[0,j].plot(grid,native,color=COLORS[model],lw=2)
        axes[0,j].plot(grid,changed,color=COLORS[model],lw=1.5,ls="--")
        keep=(x>=.02)&(x<=.25); x=x[keep];y=y[keep]
        axes[0,j].errorbar(x[::4],y[::4],yerr=.00065,fmt="o",mfc="white",ms=4,color=COLORS[model],lw=.7)
        axes[0,j].set_title(LABELS[model])
        axes[1,j].plot(x,100*(np.interp(np.log(x),np.log(grid),native)/y-1),color=COLORS[model])
        axes[1,j].plot(x,100*(np.interp(np.log(x),np.log(grid),changed)/y-1),color=COLORS[model],ls="--")
        axes[1,j].axhline(0,color="gray",lw=.8)
        axes[1,j].set_xlabel(r"$k\ [h\,\mathrm{Mpc}^{-1}]$")
        for ax in axes[:,j]: ax.set_xscale("log");ax.set_xlim(.02,.25);ax.grid(alpha=.2)
    axes[0,0].set_ylabel(r"$f(k)$");axes[1,0].set_ylabel("Residual / paper [%]")
    save(fig,out,"paper_growth_audit")

    fig, axes=plt.subplots(2,2,figsize=(12.5,8),sharex=True)
    fig.subplots_adjust(top=.79,bottom=.1,left=.08,right=.98,hspace=.3,wspace=.22)
    fig.suptitle("Published Fig. 6 versus fkPT2 with the paper's parameters",x=.08,y=.97,ha="left",fontsize=17,weight="bold")
    fig.text(.08,.92,"Ωm = 0.281, Ωb = 0.046, h = 0.697, ns = 0.971, σ8(z=0) = 0.848",fontsize=11)
    fig.text(.08,.88,"Lines: native fkPT2; dotted: f(k) IR diagnostic; circles: raster digitization. P0 uses zero unreported stochastic term.",fontsize=9.5)
    for j,halo in enumerate(TABLE1):
        for i,ell in enumerate((0,2)):
            ax=axes[i,j]
            for model in models:
                result=results[halo][model]; col=1 if ell==0 else 2
                x,y=reference_curve(absolute,halo,model,ell)
                ax.plot(result.multipoles[:,0],result.multipoles[:,0]*result.multipoles[:,col],color=COLORS[model],label=LABELS[model],lw=1.8)
                a=alternate[halo][model];ax.plot(a[:,0],a[:,0]*a[:,col],color=COLORS[model],ls=":",lw=1.5)
                indices=np.arange(0,len(x),max(1,len(x)//32))
                ax.plot(x[indices],y[indices],"o",mfc="white",ms=3.5,mew=.9,color=COLORS[model])
            ax.set_title(f"{halo.capitalize()} · "+("monopole" if ell==0 else "quadrupole"))
            ax.set_xlim(.025,.25);ax.grid(alpha=.2)
            ax.set_ylabel(rf"$kP_{ell}(k)\ [(\mathrm{{Mpc}}/h)^2]$")
            if i==1:ax.set_xlabel(r"$k\ [h\,\mathrm{Mpc}^{-1}]$")
    fig.legend(*axes[0,0].get_legend_handles_labels(),loc="upper center",bbox_to_anchor=(.55,.855),ncol=3,frameon=False)
    save(fig,out,"paper_multipoles_overlay")

    fig,axes=plt.subplots(2,2,figsize=(12.5,7.2),sharex=True)
    fig.subplots_adjust(top=.81,bottom=.11,left=.08,right=.98,hspace=.27,wspace=.22)
    fig.suptitle("Fractional residuals against digitized published curves",x=.08,y=.97,ha="left",fontsize=17,weight="bold")
    fig.text(.08,.91,"No nuisance refitting; shaded range extends beyond k = 0.17 h/Mpc. Shot-noise ambiguity affects P0.",fontsize=10)
    for j,halo in enumerate(TABLE1):
        for i,ell in enumerate((0,2)):
            ax=axes[i,j]
            for model in models:
                x,y=reference_curve(absolute,halo,model,ell)
                mask=(x>=.04)&(x<=.25);x=x[mask];y=y[mask]
                result=results[halo][model];col=1 if ell==0 else 2
                pred=x*np.interp(x,result.multipoles[:,0],result.multipoles[:,col])
                ax.plot(x,100*(pred/y-1),color=COLORS[model],label=LABELS[model],lw=1.8)
            ax.axhline(0,color="gray",lw=.8);ax.axvspan(.17,.25,color="gray",alpha=.08)
            ax.set_title(f"{halo.capitalize()} · "+("P0" if ell==0 else "P2"))
            ax.set_xlim(.04,.25);ax.grid(alpha=.2);ax.set_ylabel("(fkPT2 / paper − 1) [%]")
            if i==1:ax.set_xlabel(r"$k\ [h\,\mathrm{Mpc}^{-1}]$")
    fig.legend(*axes[0,0].get_legend_handles_labels(),loc="upper center",bbox_to_anchor=(.55,.875),ncol=3,frameon=False)
    save(fig,out,"paper_multipole_residuals")


def save(fig, out, name):
    for ext in ("png","svg"):fig.savefig(out/f"{name}.{ext}",dpi=200,facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    main()

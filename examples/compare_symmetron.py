#!/usr/bin/env python3
"""Plot LCDM, fast Symmetron and Hu-Sawicki F6 using one z=0.5 linear input.

Run from the checkout after make fkpt2py:
    python3 examples/compare_symmetron.py --input path/to/class_linear_pk.dat
The input must be LCDM at z=0.5 with the selected Om and h. Outputs contain
figures, the numerical tables, exact solver settings and input checksum.
"""

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "python"))
os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "fkpt2-matplotlib"))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import fkpt2


MODELS = {
    "LCDM": dict(model="LCDM"),
    "Symmetron": dict(model="Symmetron", modelOptions="beta0=1,m0=1,a_ssb=0.5"),
    "F6": dict(model="HS", fR0=1e-6),
}
LABELS = {"LCDM": r"$\Lambda$CDM", "Symmetron": "Symmetron", "F6": "Hu–Sawicki F6"}
COLORS = {"LCDM": "#4b5563", "Symmetron": "#0072b2", "F6": "#d55e00"}
STYLES = {"LCDM": "-", "Symmetron": "-", "F6": "--"}


def interpolate(k, table, column):
    return np.interp(np.log(k), np.log(table[:, 0]), table[:, column])


def line(axis, name, x, y):
    axis.plot(x, y, color=COLORS[name], linestyle=STYLES[name], linewidth=2.1,
              label=LABELS[name])


def decorate(axis):
    axis.spines[["top", "right"]].set_visible(False)
    axis.grid(axis="both", color="#dfe4ea", alpha=0.8, linewidth=0.65)
    axis.set_axisbelow(True)


def save_figure(fig, directory, name):
    for suffix in ("png", "svg"):
        fig.savefig(directory / f"{name}.{suffix}", dpi=220, facecolor="white")
    plt.close(fig)


def figures(results, output, om, h, kmin, kmax):
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11,
                         "axes.labelsize": 12, "axes.titlesize": 13,
                         "legend.fontsize": 11, "svg.fonttype": "none"})
    k = np.geomspace(kmin, kmax, 600)
    growth = {name: interpolate(k, result.linear, 2) for name, result in results.items()}
    fig, axes = plt.subplots(2, 1, figsize=(8.8, 6.7), sharex=True,
                             gridspec_kw={"height_ratios": [3, 1.35]})
    fig.subplots_adjust(left=0.13, right=0.97, bottom=0.11, top=0.80, hspace=0.08)
    fig.suptitle("Linear growth rate at z = 0.5", x=0.13, y=0.97,
                 ha="left", fontsize=18, fontweight="bold")
    fig.text(0.13, 0.915, rf"$\Omega_m={om:g}$, $h={h:g}$  |  "
             r"Symmetron: $\beta_0=1$, $m_0=1\,h/\mathrm{Mpc}$, $a_{\rm ssb}=0.5$",
             fontsize=10, color="#4b5563")
    fig.text(0.13, 0.88, r"F6: $|f_{R0}|=10^{-6}$  ·  same flat $\Lambda$CDM background",
             fontsize=10, color="#4b5563")
    for name in results:
        line(axes[0], name, k, growth[name])
    axes[0].set_ylabel(r"$f(k)=d\ln D_+(k)/d\ln a$")
    axes[0].legend(loc="upper left", frameon=False)
    axes[1].axhline(0, color=COLORS["LCDM"], linewidth=1.0)
    for name in ("Symmetron", "F6"):
        line(axes[1], name, k, 100*(growth[name]/growth["LCDM"] - 1))
    axes[1].set_ylabel("Relative to\nΛCDM [%]", fontsize=11)
    axes[1].set_xlabel(r"$k\ [h\,\mathrm{Mpc}^{-1}]$")
    for axis in axes:
        axis.set_xscale("log")
        axis.set_xlim(kmin, kmax)
        decorate(axis)
    save_figure(fig, output, "growth_rate_z05")

    fig, axes = plt.subplots(2, 3, figsize=(13.5, 7.2), sharex="col",
                             gridspec_kw={"height_ratios": [3, 1.45]})
    fig.subplots_adjust(left=0.08, right=0.98, bottom=0.13, top=0.74,
                        wspace=0.27, hspace=0.12)
    fig.suptitle("Redshift-space power-spectrum multipoles", x=0.08, y=0.97,
                 ha="left", fontsize=19, fontweight="bold")
    fig.text(0.08, 0.92, rf"$z=0.5$, $\Omega_m={om:g}$, $h={h:g}$  |  "
             r"$b_1=1$, $b_2=b_{s^2}=b_{3\rm nl}=0$  |  EFT and shot-noise terms = 0",
             fontsize=11, color="#4b5563")
    fig.text(0.08, 0.875, r"Symmetron: $\beta_0=1$, $m_0=1\,h/\mathrm{Mpc}$, "
             r"$a_{\rm ssb}=0.5$  |  F6: $|f_{R0}|=10^{-6}$", fontsize=11, color="#4b5563")
    multipoles = {name: result.multipoles for name, result in results.items()}
    for col, (ell, label) in enumerate(((0, "Monopole"), (2, "Quadrupole"), (4, "Hexadecapole"))):
        baseline = multipoles["LCDM"][:, col + 1]
        km = multipoles["LCDM"][:, 0]
        for name, table in multipoles.items():
            np.testing.assert_array_equal(table[:, 0], km)
            line(axes[0, col], name, km, km*table[:, col + 1])
        axes[0, col].set_title(rf"{label} ($\ell={ell}$)", pad=12)
        axes[1, col].axhline(0, color=COLORS["LCDM"], linewidth=1.0)
        if np.any(baseline <= 0):
            raise ValueError("A baseline multipole crosses zero; fractional differences require a different scale range")
        for name in ("Symmetron", "F6"):
            line(axes[1, col], name, km, 100*(multipoles[name][:, col + 1]/baseline - 1))
        axes[1, col].set_xlabel(r"$k\ [h\,\mathrm{Mpc}^{-1}]$")
        for axis in axes[:, col]:
            axis.set_xlim(0, kmax)
            axis.ticklabel_format(axis="y", style="sci", scilimits=(-3, 4), useMathText=True)
            decorate(axis)
    axes[0, 0].set_ylabel(r"$kP_\ell(k)\ [(\mathrm{Mpc}/h)^2]$")
    axes[1, 0].set_ylabel("Relative to\nΛCDM [%]", fontsize=11)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.54, 0.835),
               ncol=3, frameon=False)
    fig.text(0.08, 0.035, "One-loop fkPT with a shared CLASS linear spectrum and primordial amplitude; "
             "bias and EFT parameters are held fixed.", fontsize=10, color="#4b5563")
    save_figure(fig, output, "multipoles_z05")

    np.savetxt(output / "growth_comparison.csv",
               np.column_stack((k, *growth.values())), delimiter=",",
               header="k_h_Mpc," + ",".join(f"f_{name}" for name in growth), comments="", fmt="%.15e")
    np.savetxt(output / "multipoles_comparison.csv",
               np.column_stack((km, *(result.multipoles[:, 1:] for result in results.values()))),
               delimiter=",", header="k_h_Mpc," + ",".join(
                   f"P{ell}_{name}" for name in results for ell in (0, 2, 4)), comments="", fmt="%.15e")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=PROJECT / "Output_Symmetron_comparison_z05")
    parser.add_argument("--om", type=float, default=0.3)
    parser.add_argument("--h", type=float, default=0.67)
    parser.add_argument("--kmax", type=float, default=0.25)
    parser.add_argument("--nquad", type=int, default=800)
    parser.add_argument("--check-convergence", action="store_true")
    args = parser.parse_args()
    spectrum = args.input.resolve()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    k, power = np.loadtxt(spectrum, usecols=(0, 1), unpack=True)
    common = dict(zout=0.5, Om=args.om, h=args.h, kmin=0.001, kmax=args.kmax,
                  Nk=301, nquadSteps=args.nquad, eps=1e-9, integration_method="rkqs",
                  is_PS_input_LCDM=1, b1=1.0, b2=0.0, bs2=0.0, b3nl=0.0,
                  alpha0=0.0, alpha2=0.0, alpha4=0.0, ctilde=0.0,
                  pshotp=0.0, alpha0shot=0.0, alpha2shot=0.0, screening=1.0,
                  numberThreads=1, clpt=False, gsm=False, tauini=-4.0)
    results = {}
    metadata = {"input": str(spectrum), "input_sha256": hashlib.sha256(spectrum.read_bytes()).hexdigest(),
                "common_parameters": common, "model_parameters": MODELS, "summary": {},
                "growth_interpolation": "linear in log(k)", "multipole_units": "(Mpc/h)^3"}
    for name, parameters in MODELS.items():
        result = fkpt2.compute(k, power, parameters={**common, **parameters})
        results[name] = result
        assert np.isfinite(result.linear).all() and np.isfinite(result.multipoles).all()
        directory = output / name
        directory.mkdir(exist_ok=True)
        for field in ("linear", "multipoles", "kfunctions", "kfunctions_nw"):
            np.savetxt(directory / f"{field}.txt", getattr(result, field), fmt="%.15e",
                       header=" ".join(fkpt2.column_names(field)))
        metadata["summary"][name] = dict(f0=result.f0, sigma8_z05=result.sigma8)
        print(f"{name}: f0={result.f0:.9f}, sigma8(z=0.5)={result.sigma8:.9f}", flush=True)
    if args.check_convergence:
        coarse = max(3, 3*args.nquad//4)
        checks = {}
        for name, parameters in MODELS.items():
            trial = fkpt2.compute(k, power, parameters={**common, **parameters, "nquadSteps": coarse})
            delta = trial.multipoles[:, 1:]/results[name].multipoles[:, 1:] - 1
            checks[name] = {f"P{ell}_max_fractional_change": float(np.max(np.abs(delta[:, col])))
                            for col, ell in enumerate((0, 2, 4))}
        metadata["convergence"] = dict(nquad_coarse=coarse, nquad_final=args.nquad, results=checks)
        print("Radial quadrature check:", json.dumps(metadata["convergence"]), flush=True)
    figures(results, output, args.om, args.h, common["kmin"], args.kmax)
    rows = []
    for kval in (0.01, 0.05, 0.1, 0.15, 0.17, 0.2, 0.25):
        if kval > args.kmax:
            continue
        for name, result in results.items():
            row = {"model": name, "k_h_Mpc": kval}
            quantities = {"f": float(interpolate(kval, result.linear, 2))}
            baseline = {"f": float(interpolate(kval, results["LCDM"].linear, 2))}
            for col, ell in enumerate((0, 2, 4), 1):
                quantities[f"P{ell}"] = float(interpolate(kval, result.multipoles, col))
                baseline[f"P{ell}"] = float(interpolate(kval, results["LCDM"].multipoles, col))
            for quantity, value in quantities.items():
                row[quantity] = value
                row[f"{quantity}_difference_percent"] = 100*(value/baseline[quantity] - 1)
            rows.append(row)
    metadata["selected_k"] = rows
    (output / "comparison_metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(f"Saved plots, tables and metadata to {output}", flush=True)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Check numerical stability and EFT conventions of the paper comparison.

Run reproduce_symmetron_paper.py with nquadSteps=800 first. A standalone
CLASS executable is optional if class/dense_z2_pk.dat already exists.
"""
import argparse
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

import reproduce_symmetron_paper as paper


def compare_tables(table, reference):
    # Saved tables contain 15 decimal places, so allow serialization rounding.
    if table.shape != reference.shape or not np.allclose(table[:, 0], reference[:, 0], rtol=2e-14, atol=0):
        raise AssertionError("Output k grids differ")
    comparison = {}
    for upper in (.17, .25):
        keep = (table[:, 0] >= .04) & (table[:, 0] <= upper)
        comparison[str(upper)] = {
            f"P{ell}_max_change_percent": float(np.max(np.abs(table[keep, col]/reference[keep, col]-1))*100)
            for ell, col in ((0, 1), (2, 2))
        }
    return comparison


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=paper.PROJECT / "Output_Symmetron_paper_z05")
    parser.add_argument("--class-binary", type=Path)
    args = parser.parse_args()
    out = args.output.resolve()
    record = json.loads((out / "paper_comparison.json").read_text())
    if record["common_parameters"]["nquadSteps"] != 800:
        parser.error("Primary comparison must use nquadSteps=800")
    source = Path(record["input"])
    if hashlib.sha256(source.read_bytes()).hexdigest() != record["input_sha256"]:
        raise AssertionError("Primary input checksum changed")
    k, pk = np.loadtxt(source, unpack=True)
    dense = out / "class/dense_z2_pk.dat"
    if args.class_binary:
        dense = paper.generate_class(args.class_binary, out, "dense", {
            "k_scalar_k_per_decade_for_pk": 100,
            "k_scalar_k_per_decade_for_bao": 200,
        })
    dense_input = np.loadtxt(dense, unpack=True) if dense.exists() else None
    rows = paper.read_rows(out / "published/figure6_absolute.csv")
    quadrature, sampling, eft = {}, {}, {}
    for halo in paper.TABLE1:
        quadrature[halo] = {}; sampling[halo] = {}; eft[halo] = {}
        for model, gravity in paper.GRAVITY.items():
            folder = out / halo / model
            meta = record["results"][halo][model]
            par = meta["parameters"]
            common = {**record["common_parameters"], **par, **gravity}
            result = SimpleNamespace(**{
                name: np.loadtxt(folder / f"{name}.txt")
                for name in ("linear", "kfunctions", "kfunctions_nw", "multipoles")
            }, f0=meta["f0"])
            lower = paper.fkpt2.compute(k, pk, parameters={**common, "nquadSteps": 600})
            quadrature[halo][model] = compare_tables(lower.multipoles, result.multipoles)
            if dense_input is not None:
                higher = paper.fkpt2.compute(*dense_input, parameters=common)
                sampling[halo][model] = compare_tables(higher.multipoles, result.multipoles)
            baseline, _ = paper.reconstruct(result, par, constants=meta["constants"])
            row = paper.TABLE1[halo]["LCDM" if model == "LCDM" else "F6"]
            variants = {
                "literal_Eq4_42_no_sigma_v4": {**par, "ctilde": par["ctilde"]/meta["constants"]["sigma2v"]**2},
                "table_c_l_used_as_angular_alpha": {**par, "alpha0": row[2], "alpha2": row[3], "alpha4": row[4]},
            }
            eft[halo][model] = {}
            for label, profile in variants.items():
                alt, _ = paper.reconstruct(result, profile, rate="fk", constants=meta["constants"])
                alt[:, 1:] += result.multipoles[:, 1:] - baseline[:, 1:]
                np.savetxt(folder / f"{label}.txt", alt, header="k P0 P2 P4")
                eft[halo][model][label] = {}
                for ell, col in ((0, 1), (2, 2)):
                    x, y = paper.reference_curve(rows, halo, model, ell)
                    grid = np.linspace(.04, .17, 401)
                    obs = np.interp(grid, x, y)
                    pred = grid*np.interp(grid, alt[:, 0], alt[:, col])
                    eft[halo][model][label][f"P{ell}"] = paper.stats(100*(pred/obs-1))
            print(halo, model, quadrature[halo][model]["0.17"], flush=True)
    provenance = dict(primary_input_sha256=record["input_sha256"],
                      common_parameters=record["common_parameters"])
    files = {
        "quadrature_check.json": {**provenance, "comparison": "nquadSteps 600 versus 800, identical k grids", "results": quadrature},
        "EFT_convention_diagnostics.json": {**provenance,
            "interpretation": "Sensitivity diagnostics only. Primary parameters are unchanged. The c_l-as-alpha case intentionally skips the required Legendre conversion. Eq4.42 omits sigma_v^4, whereas native fkPT2 and Eq4.54 in ref43 include it. Both cases use the f(k)-IR diagnostic.",
            "results": eft},
    }
    if dense_input is not None:
        files["input_sampling_check.json"] = {**provenance,
            "comparison": "CLASS default sampling versus k_scalar_k_per_decade_for_pk=100 and k_scalar_k_per_decade_for_bao=200",
            "dense_input_points": len(dense_input[0]),
            "dense_input_sha256": hashlib.sha256(dense.read_bytes()).hexdigest(),
            "results": sampling}
    for name, data in files.items():
        (out / name).write_text(json.dumps(data, indent=2)+"\n")
    paper.write_report(record, out)
    if dense_input is None:
        print("Dense input check skipped; supply --class-binary to generate it.")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Regenerate CLASS and native loop tables for signed-shot paper refits.

All outputs are new; earlier Omega_m=.30 calculations are read only.
The paper cosmology (Omega_m=.281) is the default. Gravity is fixed.
"""
import argparse
import importlib
import json
from pathlib import Path
import re
import shutil
import sys
import time

import numpy as np

PROJECT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--class-binary", type=Path, required=True)
    parser.add_argument("--omega-m", type=float, default=.281)
    parser.add_argument("--output", type=Path, default=PROJECT/"Output_SymmetronFull_vs_fast_Om0281_z05")
    parser.add_argument("--baseline", type=Path, default=PROJECT/"Output_SymmetronFull_vs_fast_Om030_z05")
    parser.add_argument("--backend-path", type=Path)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--dense-input", action="store_true", help="Use 100/200 points per k decade for the primary CLASS input; check against 200/400")
    args = parser.parse_args()
    source, out = args.baseline.resolve(), args.output.resolve()
    if source == out or source in out.parents or out in source.parents:
        parser.error("Use separate non-nested input and output directories")
    if not .046 < args.omega_m < 1. or args.threads < 1:
        parser.error("Require .046 < Omega_m < 1 and positive threads")
    if (out/"comparison.json").exists():
        parser.error("Completed output exists; use a new output directory")
    sys.path.insert(0, str(args.backend_path.resolve() if args.backend_path else PROJECT/"python"))
    fkpt2 = importlib.import_module("fkpt2")
    paper = importlib.import_module("reproduce_symmetron_paper")
    core = importlib.import_module("refit_symmetron_biases")
    audit = importlib.import_module("audit_symmetron_conventions")
    old_path = source/"comparison.json"; old = json.loads(old_path.read_text())
    old_hash = core.digest(old_path)
    assert core.digest(old["digitization"]["pdf"]) == old["digitization"]["pdf_sha256"]
    assert "SymmetronFull" in fkpt2.available_models()
    out.mkdir(parents=True, exist_ok=True); (out/"published").mkdir(exist_ok=True)
    shutil.copy2(__file__, out/"preparation_script_at_compute.py")
    for name in ("figure6_absolute.csv", "figure3_growth_z05.csv", "digitization.json"):
        shutil.copy2(source/"published"/name, out/"published"/name)
    cosmo = {**paper.COSMOLOGY, "Om": args.omega_m}
    omega_cdm = (cosmo["Om"]-cosmo["Omega_b"])*cosmo["h"]**2
    print("Regenerating CLASS:", cosmo, flush=True)
    sampling = {"k_scalar_k_per_decade_for_pk": 100, "k_scalar_k_per_decade_for_bao": 200} if args.dense_input else {}
    spectrum = paper.generate_class(args.class_binary, out, "paper_refit", {"omega_cdm": omega_cdm, **sampling})
    k, pk = np.loadtxt(spectrum, unpack=True)
    k0, pk0 = np.loadtxt(out/"class/paper_refit_z1_pk.dat", unpack=True)
    s0, sz = audit.sigma8(k0, pk0), audit.sigma8(k, pk)
    np.testing.assert_allclose(s0, cosmo["sigma8_today"], rtol=2e-6)
    resolved = (out/"class/paper_refit_parameters.ini").read_text()
    As = float(re.search(r"^A_s\s*=\s*([0-9.eE+-]+)", resolved, re.M)[1])
    # A second CLASS run checks sampling at the same cosmology and normalization.
    dense = paper.generate_class(args.class_binary, out, "paper_refit_dense", {
        "omega_cdm": omega_cdm, "k_scalar_k_per_decade_for_pk": 200 if args.dense_input else 100,
        "k_scalar_k_per_decade_for_bao": 400 if args.dense_input else 200})
    kd, pd = np.loadtxt(dense, unpack=True)
    keep = (k >= .005)&(k <= .27)
    interpolated = np.exp(np.interp(np.log(k[keep]), np.log(kd), np.log(pd)))
    dense_error = float(np.max(np.abs(interpolated/pk[keep]-1)))
    common = {**old["common_parameters"], "Om": cosmo["Om"], "h": cosmo["h"],
        "numberThreads": args.threads, "Nk": 301, "nquadSteps": 800, "eps": 1e-9}
    record = dict(cosmology=cosmo, common_parameters=common, gravity=old["gravity"],
        nuisance=old["nuisance"], nuisance_policy="F6-table vectors only anchor the loop calculation; refits free biases and all five EFT/shot terms",
        input=str(spectrum), input_sha256=core.digest(spectrum), digitization=old["digitization"],
        backend=str(Path(fkpt2.__file__).resolve()), backend_sha256=core.digest(fkpt2.__file__),
        baseline=str(source), baseline_metadata_sha256=old_hash,
        primary_IR="f(k) for MG; native f0-IR saved as a control", results={}, numerical_checks={},
        class_regeneration=dict(binary=str(args.class_binary.resolve()), binary_sha256=core.digest(args.class_binary),
            A_s=As, sigma8_z0=s0, sigma8_z05=sz, omega_b=cosmo["Omega_b"]*cosmo["h"]**2,
            omega_cdm=omega_cdm, N_ncdm=0, N_ur=3.046, dense_input_sha256=core.digest(dense),
            primary_sampling=sampling or "CLASS defaults", dense_sampling_max_PL_relative_change=dense_error),
        source_sha256={f: core.digest(PROJECT/f) for f in ("examples/prepare_symmetron_paper_cosmology.py",
            "examples/reproduce_symmetron_paper.py", "addons/model_SymmetronFull/model_symmetron_full.c",
            "addons/model_Symmetron/model_symmetron.c", "addons/model_HS/model_hs.c", "source/rsd.c")})
    for halo, nuisance in record["nuisance"].items():
        record["results"][halo] = {}
        linear = {}
        for name, gravity in record["gravity"].items():
            pars = {**common, **nuisance, **gravity}
            print("Native loops:", halo, name, flush=True); start = time.monotonic()
            result = fkpt2.compute(k, pk, parameters=pars)
            constants = paper.native_constants(spectrum, pars)
            f0 = paper.reconstruct(result, nuisance, constants=constants)[0]
            error = float(np.max(np.abs(f0[:, 1:]-result.multipoles[:, 1:])/np.abs(result.multipoles[:, 1:2])))
            assert error < 2e-5, (halo, name, error)
            fk = paper.reconstruct(result, nuisance, rate="fk", constants=constants)[0]
            fk[:, 1:] += result.multipoles[:, 1:]-f0[:, 1:]
            folder = out/halo/name; folder.mkdir(parents=True, exist_ok=True)
            for field in ("linear", "kfunctions", "kfunctions_nw"):
                np.savetxt(folder/f"{field}.txt", getattr(result, field), fmt="%.15e", header=" ".join(fkpt2.column_names(field)))
            for label, values in (("native_f0", result.multipoles), ("paper_fk", fk)):
                np.savetxt(folder/f"multipoles_{label}_IR.txt", values, fmt="%.15e", header="k P0 P2 P4")
            record["results"][halo][name] = dict(parameters=pars, constants=constants, f0=result.f0,
                sigma8_z05=result.sigma8, reconstruction_error_relative_to_P0=error, seconds=time.monotonic()-start)
            linear[name] = result.linear
            if halo == "halos1":
                # Independent radial-resolution and CLASS-sampling controls.
                checks = {}; record["numerical_checks"][name] = checks
                ref = result.multipoles[::15]
                sel = (ref[:, 0] >= .04)&(ref[:, 0] <= .17)
                for label, ik, ip, options in (("dense_CLASS", kd, pd, {}),
                        ("nquad600_vs800", k, pk, {"nquadSteps": 600})):
                    varied = fkpt2.compute(ik, ip, parameters={**pars, "Nk": 21, **options})
                    np.testing.assert_allclose(varied.multipoles[:, 0], ref[:, 0], rtol=2e-14)
                    checks[label] = {f"P{ell}_max_relative_change": float(np.max(np.abs(varied.multipoles[sel, col]/ref[sel, col]-1)))
                        for ell, col in ((0, 1), (2, 2), (4, 3))}
            print("Finished:", halo, name, record["results"][halo][name]["seconds"], flush=True)
            (out/"comparison_checkpoint.json").write_text(json.dumps(record, indent=2)+"\n")
        np.testing.assert_array_equal(linear["Symmetron"], linear["SymmetronFull"])
    assert core.digest(old_path) == old_hash
    (out/"comparison.json").write_text(json.dumps(record, indent=2)+"\n")
    print("CLASS A_s", As, "sigma8(z=0)", s0, "sigma8(z=.5)", sz, flush=True)
    print("Saved new CLASS and loop tables to", out, flush=True)


if __name__ == "__main__":
    main()

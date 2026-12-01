#!/usr/bin/env python3
"""Validate fast Symmetron against independent fixed-step growth integration."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import math
from pathlib import Path
import tempfile

import numpy as np

from test_fkpt_regression import LCDM_SPECTRUM, PROJECT, run


TABLES = {"linear": 5, "kfunctions": 30, "kfunctions_nw": 30, "rsd_multipoles": 4}
SETTINGS = dict(Nk=8, nquadSteps=60, kmax=0.2, eps=1e-9, Om=0.3, verbose=0)
DEFAULTS = dict(beta0=1.0, m0=1.0, a_ssb=0.5)


def model_options(**values):
    return ",".join(f"{key}={value}" for key, value in {**DEFAULTS, **values}.items())


def reference_growth(k, *, beta0=1.0, m0=1.0, a_ssb=0.5, Om=0.3, zout=0.5,
                     tauini=-4.0, step=1/1024):
    """Integrate (D, dD/dln(a)) with classical RK4, independent of the C solvers.

    The pre-transition and post-transition intervals have separate uniform
    grids, each ending exactly at its boundary. No SciPy dependency or fit.
    """
    k2 = np.asarray(k)**2
    y = np.full((2, len(k2)), math.exp(tauini))

    def rhs(eta, state):
        a = math.exp(eta)
        omega = Om / (Om + (1 - Om)*a**3)
        s = max(0.0, 1 - (a_ssb/a)**3)
        denominator = k2 + a*a*m0*m0*s
        force = np.divide(2*beta0*beta0*s*k2, denominator,
                          out=np.zeros_like(k2), where=denominator != 0)
        return np.array((state[1], 1.5*omega*(1 + force)*state[0]
                         - (2 - 1.5*omega)*state[1]))

    end = -math.log1p(zout)
    boundaries = sorted({tauini, end, *([math.log(a_ssb)]
                        if tauini < math.log(a_ssb) < end else [])})
    for start, stop in zip(boundaries, boundaries[1:]):
        count = math.ceil((stop - start)/step)
        h = (stop - start)/count
        for index in range(count):
            eta = start + index*h
            k1 = rhs(eta, y)
            k2_stage = rhs(eta + h/2, y + h*k1/2)
            k3 = rhs(eta + h/2, y + h*k2_stage/2)
            k4 = rhs(eta + h, y + h*k3)
            y += h/6*(k1 + 2*k2_stage + 2*k3 + k4)
    return y[0], y[1]/y[0]


def check_probe(probe, scratch):
    cases = (
        dict(zout=0.0), dict(zout=0.75, beta0=0.6, m0=0.2, a_ssb=0.4),
        dict(zout=1.0), dict(zout=1.5), dict(zout=0.5, a_ssb=0.99),
    )
    for case in cases:
        parameters = {**DEFAULTS, **case}
        z = parameters.pop("zout")
        expected_growth = []
        for method in ("rkqs", "bsstep"):
            output = run([probe, f"modelOptions={model_options(**parameters)}", f"zout={z}",
                          "Om=0.3", "eps=1e-10", f"integration_method={method}"], scratch)
            growth = []
            for line in output.splitlines():
                kind, *values = line.split()
                if kind == "growth":
                    growth.append(list(map(float, values)))
                    continue
                eta, k, mu = map(float, values)
                assert math.isfinite(mu) and mu >= 1
                # These independent limits also exercise k=0 at the transition.
                a = math.exp(eta)
                if eta <= math.log(parameters["a_ssb"]) or k == 0:
                    assert mu == 1
                else:
                    s = -math.expm1(3*(math.log(parameters["a_ssb"]) - eta))
                    expected = 1 + 2*parameters["beta0"]**2*s*k**2 / (
                        k**2 + a*a*parameters["m0"]**2*s)
                    np.testing.assert_allclose(mu, expected, rtol=4e-15, atol=0)
            growth = np.asarray(growth)
            if not expected_growth:
                d, f = reference_growth(growth[:, 0], **parameters, zout=z, step=1/8192)
                d_fine, f_fine = reference_growth(growth[:, 0], **parameters, zout=z, step=1/16384)
                np.testing.assert_allclose(d, d_fine, rtol=2e-10)
                np.testing.assert_allclose(f, f_fine, rtol=2e-10)
                expected_growth = [d_fine, f_fine]
            np.testing.assert_allclose(growth[:, 1], expected_growth[0], rtol=2e-8)
            np.testing.assert_allclose(growth[:, 2], expected_growth[1], rtol=2e-8)
    print("Symmetron: gravity limits and both ODE solvers agree with independent RK4 growth", flush=True)


def cli_case(executable, scratch, name, **options):
    output = scratch / name
    command = [executable, f"fnamePS={LCDM_SPECTRUM}", f"rootDir={output}"]
    run([*command, *(f"{key}={value}" for key, value in {**SETTINGS, **options}.items())], scratch)
    result = {}
    for table, columns in TABLES.items():
        values = np.loadtxt(output / f"{table}.txt")
        assert values.shape == (800 if table == "linear" else SETTINGS["Nk"], columns)
        assert np.isfinite(values).all()
        result[table] = values
    return result


def check_cli(executable, scratch):
    assert "Symmetron" in run([executable, "options=print-models"], scratch)
    lcdm = cli_case(executable, scratch, "lcdm", model="LCDM")
    gr = cli_case(executable, scratch, "zero", model="Symmetron", modelOptions="beta0=0")
    today = cli_case(executable, scratch, "today", model="Symmetron", modelOptions="a_ssb=1")
    for table in TABLES:
        np.testing.assert_array_equal(gr[table], lcdm[table])
        np.testing.assert_array_equal(today[table], lcdm[table])
    for z in (1.0, 1.5):
        before = cli_case(executable, scratch, f"before-{z}", model="Symmetron", zout=z)
        baseline = cli_case(executable, scratch, f"baseline-{z}", model="LCDM", zout=z)
        for table in TABLES:
            np.testing.assert_array_equal(before[table], baseline[table])

    sym = cli_case(executable, scratch, "symmetron", model="symmetron")
    negative = cli_case(executable, scratch, "negative", model="Symmetron", modelOptions="beta0=-1")
    for table in TABLES:
        np.testing.assert_array_equal(sym[table], negative[table])
    k, power, f, dplus, _ = sym["linear"].T
    d_ref, f_ref = reference_growth(k)
    np.testing.assert_allclose(dplus, d_ref, rtol=2e-7)
    np.testing.assert_allclose(f, f_ref, rtol=2e-7)
    assert f[-1] > lcdm["linear"][-1, 2]*1.05
    assert power[-1] > lcdm["linear"][-1, 1]
    np.testing.assert_allclose(power/lcdm["linear"][:, 1], (dplus/dplus[0])**2, rtol=2e-8)
    assert not np.array_equal(sym["rsd_multipoles"], lcdm["rsd_multipoles"])

    # Direct model spectra must avoid a second application of growth rescaling.
    direct = cli_case(executable, scratch, "direct", model="Symmetron", is_PS_input_LCDM=0)
    np.testing.assert_array_equal(direct["linear"][:, 1], lcdm["linear"][:, 1])
    np.testing.assert_array_equal(direct["linear"][:, 2:4], sym["linear"][:, 2:4])
    shorter = cli_case(executable, scratch, "short-range", model="Symmetron", modelOptions="m0=10")
    assert np.all(shorter["linear"][:, 2] <= f + 1e-8)
    very_short = cli_case(executable, scratch, "very-short-range", model="Symmetron",
                          modelOptions="m0=1e308")
    for table in TABLES:
        np.testing.assert_allclose(very_short[table], lcdm[table], rtol=2e-6, atol=1e-8)
    # All sampled k can be inside the fifth-force range. The amplitude and f0
    # must still reference the true k=0 mode, rather than the first table row.
    very_long = cli_case(executable, scratch, "very-long-range", model="Symmetron",
                         modelOptions="m0=1e-12")
    d_zero, _ = reference_growth(np.array([0.0]))
    np.testing.assert_allclose(very_long["linear"][:, 1]/lcdm["linear"][:, 1],
                               (very_long["linear"][:, 3]/d_zero[0])**2, rtol=2e-7)
    np.testing.assert_allclose(very_long["kfunctions"][:, -1], lcdm["kfunctions"][:, -1],
                               rtol=2e-7)
    assert very_long["linear"][0, 2] > very_long["kfunctions"][0, -1]*1.05

    # Solver convergence, including the shipped eps=1e-4 default.
    for method in ("rkqs", "bsstep"):
        for eps in (1e-4, 1e-7):
            result = cli_case(executable, scratch, f"convergence-{method}-{eps}", model="Symmetron",
                              integration_method=method, eps=eps)
            for table in TABLES:
                if table.startswith("kfunctions"):
                    # Individual loop terms can cross zero. Compare their
                    # error with the linear power entering the prediction.
                    np.testing.assert_array_less(
                        np.abs(result[table][:, 1:26] - sym[table][:, 1:26]),
                        np.broadcast_to(50*eps*sym[table][:, 26:27] + 1e-8,
                                        sym[table][:, 1:26].shape))
                    np.testing.assert_allclose(result[table][:, 26:], sym[table][:, 26:],
                                               rtol=50*eps, atol=1e-8)
                else:
                    np.testing.assert_allclose(result[table], sym[table], rtol=50*eps, atol=1e-6)

    # Parameter files and used-values reruns retain the private options.
    ini = scratch / "symmetron.ini"
    ini.write_text("model = Symmetron\nmodelOptions = beta0=0.7,m0=0.4,a_ssb=0.6\n")
    output = scratch / "ini"
    run([executable, ini, f"fnamePS={LCDM_SPECTRUM}", f"rootDir={output}",
         *(f"{key}={value}" for key, value in SETTINGS.items())], scratch)
    used = next((output / "tmp").glob("*-usedvalues"))
    rerun = scratch / "rerun"
    run([executable, used, f"rootDir={rerun}"], scratch)
    for table in TABLES:
        np.testing.assert_array_equal(np.loadtxt(output / f"{table}.txt"),
                                      np.loadtxt(rerun / f"{table}.txt"))

    invalid = (
        ({"modelOptions": "m0=0"}, "m0 > 0"),
        ({"modelOptions": "m0=-1"}, "m0 > 0"),
        ({"modelOptions": "a_ssb=0"}, "0 < a_ssb <= 1"),
        ({"modelOptions": "a_ssb=1.1"}, "0 < a_ssb <= 1"),
        ({"modelOptions": "a_ssb=0.01"}, "tauini < log(a_ssb)"),
        ({"tauini": math.log(0.5)}, "tauini < log(a_ssb)"),
        ({"modelOptions": "beta0=1e308"}, "finite 2*beta0^2"),
        ({"modelOptions": "beta0=nan"}, "Invalid modelOptions"),
        ({"modelOptions": "m0=inf"}, "Invalid modelOptions"),
        ({"modelOptions": "beta0=1,beta0=2"}, "Duplicate model option"),
        ({"modelOptions": "unknown=1"}, "Unknown model option"),
        ({"clpt": "true"}, "CLPT and GSM require nonlinear displacement kernels"),
        ({"gsm": "true"}, "CLPT and GSM require nonlinear displacement kernels"),
    )
    for options, message in invalid:
        run([executable, "model=Symmetron", f"fnamePS={LCDM_SPECTRUM}",
             f"rootDir={scratch / 'invalid'}", *(f"{key}={value}" for key, value in options.items())],
            scratch, expected_error=message)
    print("Symmetron: GR limits, spectrum normalization, convergence, options and errors passed", flush=True)
    return sym


def check_python(executable, scratch, cli):
    import fkpt2

    assert "Symmetron" in fkpt2.available_models() and "symmetron" in fkpt2.available_addons()
    k, pk = np.loadtxt(LCDM_SPECTRUM, unpack=True)
    options = dict(SETTINGS, model="Symmetron")
    solver = fkpt2.FKPT2(**options)
    one = solver.compute(k, pk, numberThreads=1)
    four = solver.compute(k, pk, numberThreads=4)
    for name, expected in cli.items():
        field = "multipoles" if name == "rsd_multipoles" else name
        np.testing.assert_allclose(getattr(one, field), expected, rtol=1e-6, atol=1e-10)
        np.testing.assert_array_equal(getattr(one, field), getattr(four, field))
    threaded_cli = cli_case(executable, scratch, "four-threads", **options, numberThreads=4)
    for name in TABLES:
        np.testing.assert_array_equal(threaded_cli[name], cli[name])
    assert one.model == "Symmetron"

    def compute(beta0):
        return solver.compute(k, pk, modelOptions=model_options(beta0=beta0)).multipoles

    serial = [compute(beta0) for beta0 in (0, 0.5, 1)]
    with ThreadPoolExecutor(max_workers=3) as pool:
        concurrent = list(pool.map(compute, (0, 0.5, 1)))
    for actual, expected in zip(concurrent, serial):
        np.testing.assert_array_equal(actual, expected)
    try:
        solver.compute(k, pk, modelOptions="m0=0")
    except ValueError as exc:
        assert "m0 > 0" in str(exc)
    else:
        raise AssertionError("Invalid Symmetron settings were accepted")
    np.testing.assert_array_equal(solver.compute(k, pk).multipoles, one.multipoles)
    print("Symmetron: CLI/Python tables, thread counts, concurrent calls and recovery passed", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fkpt2", type=Path, default=PROJECT / "fkpt2")
    parser.add_argument("--probe", type=Path)
    parser.add_argument("--python", action="store_true")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix="fkpt2-symmetron-") as directory:
        scratch = Path(directory)
        if args.probe is not None:
            check_probe(args.probe.resolve(), scratch)
        cli = check_cli(args.fkpt2.resolve(), scratch)
        if args.python:
            check_python(args.fkpt2.resolve(), scratch, cli)


if __name__ == "__main__":
    main()

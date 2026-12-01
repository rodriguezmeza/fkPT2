#!/usr/bin/env python3
"""Independent analytic checks of sigma8, angular EFT and input amplitude.

For P(k)=A/k^2, sigma_R^2=3A/(10*pi*R). This detects a spurious UV
cutoff without relying on another solver or the implementation's quadrature.
Small-amplitude spectra also give analytic Legendre EFT responses because
the IR exponent is negligible. No published-curve fitting is involved.
"""
import argparse
import math
from pathlib import Path
import re
import tempfile

import numpy as np

from test_fkpt_regression import PROJECT, run


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fkpt2", type=Path, default=PROJECT / "fkpt2")
    parser.add_argument("--python", action="store_true")
    args = parser.parse_args()
    executable = args.fkpt2.resolve()
    settings = dict(model="LCDM", Om=.281, h=.697, zout=.5, Nk=4,
                    kmin=.03, kmax=.15, nquadSteps=36, eps=1e-9,
                    b1=1.4, b2=0, bs2=0, b3nl=0, pshotp=0)
    k = np.geomspace(1e-6, 30., 601)
    with tempfile.TemporaryDirectory(prefix="fkpt2-power-conventions-") as tmp:
        scratch = Path(tmp)

        def compute(name, amplitude=1., **options):
            source = scratch / f"{name}.dat"
            np.savetxt(source, np.column_stack((k, amplitude/k**2)))
            directory = scratch / name
            stdout = run([executable, f"fnamePS={source}", f"rootDir={directory}", "verbose=1",
                          *(f"{key}={val}" for key, val in {**settings, **options}.items())], scratch)
            sigma8 = float(re.search(r"sigma8\(z=0.5\)=([0-9.eE+-]+)", stdout)[1])
            f0 = float(re.search(r"f0=([0-9.eE+-]+)", (directory / "rsd_multipoles.txt").read_text())[1])
            return (np.loadtxt(directory / "linear.txt"),
                    np.loadtxt(directory / "rsd_multipoles.txt"), sigma8, f0)

        linear, multipoles, sigma8, f0 = compute("base")
        analytic = math.sqrt(3/(80*math.pi))
        # The native spectrum starts at ~1e-5; correct the finite lower bound.
        analytic_finite = math.sqrt(analytic**2-linear[0, 0]/(2*math.pi**2))
        np.testing.assert_allclose(sigma8, analytic_finite, rtol=5e-6)
        np.testing.assert_allclose(linear[:, 1]*linear[:, 0]**2, 1., rtol=1e-9)
        scaled, _, s4, _ = compute("scaled", amplitude=4.)
        # Six-significant-digit CLI diagnostics round both operands.
        np.testing.assert_allclose(s4, 2*sigma8, rtol=1e-5)
        np.testing.assert_allclose(scaled[:, 1], 4*linear[:, 1], rtol=6e-10)
        np.testing.assert_array_equal(scaled[:, 2:4], linear[:, 2:4])
        direct, _, sd, _ = compute("direct", is_PS_input_LCDM=0)
        np.testing.assert_array_equal(direct, linear)
        assert sd == sigma8
        print("sigma8: analytic full-spectrum value, amplitude scaling and direct-input preservation passed")

        # Legendre projection of alpha0+alpha2*mu^2+alpha4*mu^4.
        tiny = 1e-6
        _, base, _, _ = compute("eft-base", amplitude=tiny)
        # Known Table 1 conversion: c0=-28.1, c2=-35.3, c4=-3.2.
        _, changed, _, _ = compute("eft", amplitude=tiny,
                                  alpha0=-11.65, alpha2=-40.95, alpha4=-14.)
        q = base[:, 0]
        # k^2*P(k)=A. IR corrections are O(A) and negligible here.
        expected = tiny*np.array([-28.1, -35.3, -3.2])
        np.testing.assert_allclose(changed[:, 1:]-base[:, 1:],
                                   np.broadcast_to(expected, (len(q), 3)), rtol=8e-5, atol=1e-10)

        # A constant stochastic contribution affects only the monopole.
        _, shot, _, _ = compute("shot", amplitude=tiny, pshotp=.1, alpha0shot=1.)
        np.testing.assert_allclose(shot[:, 1]-base[:, 1], .1, rtol=8e-7)
        # Allow the finite angular quadrature error in projecting a constant.
        np.testing.assert_allclose(shot[:, 2:], base[:, 2:], rtol=8e-7, atol=1e-10)

        # NLO coefficient is dimensionless and contains sigma_v^4. For this
        # spectrum sigma_v^2=A*(1/kmin-1/kmax)/(6*pi^2), independently known.
        small_linear, nlo, _, _ = compute("nlo", amplitude=tiny, ctilde=1e9)
        sv2 = tiny*(1/small_linear[0, 0]-1/small_linear[-1, 0])/(6*math.pi**2)
        b = settings["b1"]
        moments = np.array([b*b/5+2*b*f0/7+f0*f0/9,
                            4*b*b/7+20*b*f0/21+40*f0*f0/99,
                            8*b*b/35+48*b*f0/77+48*f0*f0/143])
        expected_nlo = (1e9*q**2*f0**4*sv2**2*tiny)[:, None]*moments
        np.testing.assert_allclose(nlo[:, 1:]-base[:, 1:], expected_nlo, rtol=3e-4, atol=1e-10)
        print("EFT: analytic Legendre conversion, sigma_v^4 NLO units and isotropic shot noise passed")

        if args.python:
            import fkpt2
            result = fkpt2.compute(k, 1/k**2, parameters=settings)
            np.testing.assert_allclose(result.sigma8, analytic_finite, rtol=1e-6)
            np.testing.assert_allclose(result.sigma8, sigma8, rtol=5e-6)
            np.testing.assert_allclose(result.multipoles, multipoles, rtol=1e-6, atol=1e-10)
            print("Cython: full-spectrum sigma8 and CLI agreement passed")


if __name__ == "__main__":
    main()

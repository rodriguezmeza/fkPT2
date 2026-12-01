#!/usr/bin/env python3
"""Refit b1,b2 plus EFT/shot noise with co-evolution and fixed gravity.

Biases are independent for each gravity model. Only the five EFT/shot
coefficients are shared in pair/triple fits, separately within each halo bin.
"""
import argparse
import csv
import hashlib
import importlib
import json
from pathlib import Path
import shutil
import sys
from types import SimpleNamespace

import numpy as np
from scipy.optimize import least_squares, minimize, LinearConstraint, linprog
from scipy.special import eval_legendre
from scipy.stats import qmc

PROJECT = Path(__file__).resolve().parents[1]
MODELS = ("F6", "Symmetron", "SymmetronFull")
GROUPS = {"full_fast": ("SymmetronFull", "Symmetron"),
          "full_F6": ("SymmetronFull", "F6"),
          "fast_F6": ("Symmetron", "F6"), "all_three": MODELS}
REF = {"F6": "F6", "Symmetron": "Symmetron", "SymmetronFull": "Symmetron"}
SCALES = np.array([30., 30., 30., .5, 1000.])
NAMES = ("alpha0", "alpha2", "alpha4", "ctilde", "pshotp")
TRANSFORM = np.eye(5)
TRANSFORM[:3, :3] = [[1, -.5, 3/8], [0, 3/2, -15/4], [0, 0, 35/8]]
COLORS = {"F6": "#d55e00", "Symmetron": "#0072b2", "SymmetronFull": "#8c3ca0"}
LABELS = {"F6": "F6", "Symmetron": "Fast Symmetron", "SymmetronFull": "SymmetronFull"}
POINTS = np.array([[1., 0.], [2., 0.], [3., 0.], [1., 1.], [1., -1.], [2., 1.]])


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def plain(value):
    if isinstance(value, np.ndarray): return value.tolist()
    if isinstance(value, np.generic): return value.item()
    if isinstance(value, dict): return {k: plain(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)): return [plain(v) for v in value]
    return value


def biases(b1, b2):
    return dict(b1=float(b1), b2=float(b2), bs2=-4*(b1-1)/7, b3nl=32*(b1-1)/315)


def monomials(b, d):
    return np.array([1., b, d, b*b, b*d, d*d])


def coefficients(values, points=POINTS):
    V = np.array([monomials(*p) for p in points])
    return np.moveaxis(np.tensordot(np.linalg.inv(V), np.asarray(values), axes=(1, 0)), 0, -1)


def c_coefficients(values):
    V = np.array([[1., b, b*b] for b in (1., 2., 3.)])
    return np.moveaxis(np.tensordot(np.linalg.inv(V), np.asarray(values), axes=(1, 0)), 0, -1)


def interpolate(x, a, q):
    shape = a.shape[1:]
    return np.column_stack([np.interp(q, x, col) for col in a.reshape(len(x), -1).T]).reshape((len(q),)+shape)


def project(a, mu, weights):
    return np.stack([np.sum(a*(weights*eval_legendre(ell, mu))[None, :, None], axis=1)*(2*ell+1)/2
                     for ell in (0, 2, 4)], axis=1)


def load_result(source, record, model):
    folder = source/"halos1"/model
    meta = record["results"]["halos1"][model]
    return SimpleNamespace(**{f: np.loadtxt(folder/f"{f}.txt") for f in ("linear", "kfunctions", "kfunctions_nw")},
        multipoles=np.loadtxt(folder/"multipoles_native_f0_IR.txt"), f0=meta["f0"])


def build_templates(paper, fixedfit, fkpt2, source, record, out, threads, ir_settings=None):
    """Exact quadratic bias polynomial and bias-dependent NLO response.

    Native fast/F6 coefficients anchor the f0 multipoles. Full-minus-fast
    loop differences and the f(k)-IR change are reconstructed from saved
    loops, then checked with independent native Full reruns.
    """
    folder = out/"templates"; folder.mkdir(parents=True, exist_ok=True)
    ir_settings = dict(ir_settings or {})
    fingerprint = dict(schema=2, input_sha256=record["input_sha256"], backend=digest(fkpt2.__file__),
        metadata=digest(source/"comparison.json"), assembly=digest(PROJECT/"examples/reproduce_symmetron_paper.py"),
        response=digest(PROJECT/"examples/fit_symmetron_full_paper.py"), builder=digest(__file__), ir_settings=ir_settings)
    info = folder/"provenance.json"
    if info.exists() and json.loads(info.read_text()) == fingerprint and all((folder/f"{m}.npz").exists() for m in MODELS):
        print("Reusing verified polynomial templates", flush=True)
        return {m: dict(np.load(folder/f"{m}.npz")) for m in MODELS}
    kinput, pinput = np.loadtxt(record["input"], unpack=True)
    common = {**record["common_parameters"], "numberThreads": threads,
              "alpha0": 0., "alpha2": 0., "alpha4": 0., "ctilde": 0.,
              "pshotp": 0., "alpha0shot": 1., "alpha2shot": 0.}
    mu = np.linspace(0., 1., 129); gl, gw = np.polynomial.legendre.leggauss(16)
    models = {}; native = {}
    for name in MODELS:
        print("Building quadratic bias templates:", name, flush=True)
        result = load_result(source, record, name)
        for field in ("linear", "kfunctions", "kfunctions_nw"):
            np.testing.assert_array_equal(getattr(result, field), np.loadtxt(source/"halos2"/name/f"{field}.txt"))
        const = record["results"]["halos1"][name]["constants"]
        raw_mp, raw_ang, raw_gl = {}, {}, {}
        for rate in ("f0", "fk"):
            settings = ir_settings if rate == "fk" else {}
            mp, angular, glangular = [], [], []
            for b, d in POINTS:
                pars = {**common, **biases(b, d)}
                mp.append(paper.reconstruct(result, pars, rate=rate, constants=const, **settings)[0][:, 1:])
                angular.append(paper.reconstruct(result, pars, rate=rate, constants=const, angular_mu=mu, **settings)[0][:, 1:])
                glangular.append(paper.reconstruct(result, pars, rate=rate, constants=const, angular_mu=gl, **settings)[0][:, 1:])
            raw_mp[rate] = coefficients(mp)
            raw_ang[rate] = coefficients(angular)
            raw_gl[rate] = coefficients(glangular)
        if name != "SymmetronFull":
            mp = []; zeros = []
            for b, d in POINTS:
                r = fkpt2.compute(kinput, pinput, parameters={**common, **record["gravity"][name], **biases(b, d)})
                zeros.append(r.multipoles[:, 1:]); mp.append(r.multipoles[:, 1:])
                np.testing.assert_allclose(r.kfunctions, result.kfunctions, rtol=3e-11, atol=1e-8)
            nb = coefficients(mp)
            ct = []
            for i, b in enumerate((1., 2., 3.)):
                r = fkpt2.compute(kinput, pinput, parameters={**common, **record["gravity"][name], **biases(b, 0.), "ctilde": 1.})
                ct.append(r.multipoles[:, 1:]-zeros[i])
            nc = c_coefficients(ct)
            eft = []
            for j in range(3):
                theta = np.zeros(5); theta[j] = 100.
                opts = dict(zip(NAMES, TRANSFORM@theta))
                r = fkpt2.compute(kinput, pinput, parameters={**common, **record["gravity"][name], **biases(1., 0.), **opts})
                eft.append((r.multipoles[:, 1:]-zeros[0])/100)
            ne = np.stack(eft, axis=-1)
        else:
            nb = native["Symmetron"]["base"]+raw_mp["f0"]-native["Symmetron"]["raw_base"]
            nc, ne = native["Symmetron"]["nlo"], native["Symmetron"]["eft"]
        native[name] = dict(base=nb, nlo=nc, eft=ne, raw_base=raw_mp["f0"])
        model = dict(k=result.kfunctions[:, 0], mu=mu, linear=result.linear,
                     sigma=np.array([const["sigma2v"], const["Sigma2"], const["deltaSigma2"]]), f0=np.array(result.f0))
        # EFT/shot terms and the NLO term are independent of b2. The NLO
        # coefficient is a quadratic polynomial in b1, not a fixed template.
        raw_ct = {}; raw_eft = {}; raw_ctgl = {}; raw_eftgl = {}
        for rate in ("f0", "fk"):
            effective = dict(const)
            if rate == "fk" and ir_settings:
                # Compute IR constants once, retaining the native sigma_v^2.
                effective = paper.reconstruct(result, {**common, **biases(1., 0.)},
                    rate=rate, constants=const, **ir_settings)[1]
            raw_ct[rate] = c_coefficients([fixedfit.angular_response(paper, result, biases(b, 0), effective, mu, rate)[:, :, 3] for b in (1., 2., 3.)])
            raw_eft[rate] = fixedfit.angular_response(paper, result, biases(1., 0), effective, mu, rate)[:, :, :3]
            raw_ctgl[rate] = c_coefficients([fixedfit.angular_response(paper, result, biases(b, 0), effective, gl, rate)[:, :, 3] for b in (1., 2., 3.)])
            raw_eftgl[rate] = fixedfit.angular_response(paper, result, biases(1., 0), effective, gl, rate)[:, :, :3]
        leg = np.stack([eval_legendre(ell, mu) for ell in (0, 2, 4)])
        corrections = dict(base=nb-raw_mp["f0"], eft=ne-project(raw_eftgl["f0"], gl, gw),
                           nlo=nc-project(raw_ctgl["f0"], gl, gw))
        for rate in ("f0", "fk"):
            model[f"base_{rate}"] = nb+raw_mp[rate]-raw_mp["f0"]
            model[f"eft_{rate}"] = ne+project(raw_eftgl[rate]-raw_eftgl["f0"], gl, gw)
            model[f"nlo_{rate}"] = nc+project(raw_ctgl[rate]-raw_ctgl["f0"], gl, gw)
            for term, raw in (("base", raw_ang[rate]), ("eft", raw_eft[rate]), ("nlo", raw_ct[rate])):
                model[f"angular_{term}_{rate}"] = raw+np.einsum("klt,lm->kmt", corrections[term], leg)
        np.savez_compressed(folder/f"{name}.npz", **model)
        models[name] = model
    info.write_text(json.dumps(fingerprint, indent=2)+"\n")
    return models


def data_case(paper, name, model, rows, halo, lower, upper, samples, rate="fk"):
    q = np.linspace(lower, upper, samples)
    def pack(a):
        v = interpolate(model["k"], a, q)
        return np.concatenate((q[:, None]*v[:, 0], q[:, None]*v[:, 1]), axis=0)
    ys, errs, layout = [], [], []
    for ell in (0, 2):
        x, y = paper.reference_curve(rows, halo, REF[name], ell)
        assert q[0] >= x[0] and q[-1] <= x[-1]
        obs = np.interp(q, x, y)
        error = np.median([float(r["kP_pixel_error"]) for r in rows if r["halo"] == halo and r["model"] == REF[name] and int(r["ell"]) == ell])
        ys.append(obs); errs.append(np.full(len(q), error)); layout.append(dict(ell=ell, k=q, reference=obs))
    aq = np.linspace(lower, upper, 129)
    norm = np.interp(aq, model["linear"][:, 0], model["linear"][:, 1])
    angular = {t: (interpolate(model["k"], model[f"angular_{t}_{rate}"], aq)/norm[:, None, None]).reshape(-1, model[f"angular_{t}_{rate}"].shape[-1])
               for t in ("base", "eft", "nlo")}
    angular["shot"] = np.broadcast_to(1/norm[:, None], (129, 129)).ravel()
    coarse = np.array([i*129+j for i in range(0, 129, 4) for j in range(0, 129, 4)])
    return dict(name=name, halo=halo, model=model, rate=rate, q=q, layout=layout,
        y=np.concatenate(ys), error=np.concatenate(errs), base=pack(model[f"base_{rate}"]),
        eft=pack(model[f"eft_{rate}"]), nlo=pack(model[f"nlo_{rate}"]),
        shot=np.r_[q, np.zeros_like(q)], angular=angular, coarse=coarse)


class Problem:
    def __init__(self, cases, fixed_c4=None, nonnegative_shot=True):
        self.cases = cases; self.n = len(cases); self.fixed_c4 = fixed_c4
        self.nonnegative_shot = nonnegative_shot
        self.free = np.array([0, 1, 3, 4] if fixed_c4 is not None else range(5))
        self.size = 2*self.n+len(self.free)
        self.y = np.concatenate([c["y"] for c in cases]); self.error = np.concatenate([c["error"] for c in cases])
        self.lower = np.full(self.size, -np.inf); self.upper = np.full(self.size, np.inf)
        self.lower[:2*self.n:2] = 1e-6
        if nonnegative_shot: self.lower[2*self.n+int(np.flatnonzero(self.free == 4)[0])] = 0.
        self.active = [c["coarse"].copy() for c in cases]
        self._cache = {}

    def theta(self, z):
        t = np.zeros(5)
        if self.fixed_c4 is not None: t[2] = self.fixed_c4
        t[self.free] = z[2*self.n:]*SCALES[self.free]
        return t

    def evaluate(self, z, angular=False, dense=False):
        key = (angular, dense, tuple(len(v) for v in self.active) if angular and not dense else ())
        cached = self._cache.get(key)
        if cached is not None and np.array_equal(z, cached[0]): return cached[1]
        theta = self.theta(z); pred = []; jac = []
        for i, c in enumerate(self.cases):
            b, d = z[2*i:2*i+2]
            if angular:
                a = c["angular"]
                if not dense: a = {t: v[self.active[i]] for t, v in a.items()}
            else: a = c
            nlo = a["nlo"]@np.array([1., b, b*b])
            value = a["base"]@monomials(b, d)+a["eft"]@theta[:3]+theta[3]*nlo+theta[4]*a["shot"]
            J = np.zeros((len(value), self.size))
            J[:, 2*i] = a["base"]@np.array([0., 1., 0., 2*b, d, 0.])+theta[3]*(a["nlo"]@np.array([0., 1., 2*b]))
            J[:, 2*i+1] = a["base"]@np.array([0., 0., 1., 0., b, 2*d])
            nuisance = np.column_stack((a["eft"], nlo, a["shot"]))
            J[:, 2*self.n:] = nuisance[:, self.free]*SCALES[self.free]
            pred.append(value); jac.append(J)
        result = np.concatenate(pred), np.vstack(jac)
        self._cache[key] = (np.array(z, copy=True), result)
        return result

    def residual(self, z): return (self.evaluate(z)[0]-self.y)/self.error
    def jacobian(self, z): return self.evaluate(z)[1]/self.error[:, None]

    def conditional(self, bs, positive=False):
        z = np.zeros(self.size); z[:2*self.n] = bs
        base, J = self.evaluate(z)
        A = J[:, 2*self.n:]/self.error[:, None]; y = (self.y-base)/self.error
        v = np.linalg.lstsq(A, y, rcond=1e-11)[0]
        shot = int(np.flatnonzero(self.free == 4)[0])
        if self.nonnegative_shot and v[shot] < 0:
            keep = np.arange(len(v)) != shot; v[:] = 0.; v[keep] = np.linalg.lstsq(A[:, keep], y, rcond=1e-11)[0]
        if positive:
            angular, G = self.evaluate(z, angular=True); G = G[:, 2*self.n:]
            start = v.copy(); start[shot] += max(0., float(np.max((-angular-G@v)/G[:, shot])))+1.
            sol = minimize(lambda t: float(np.mean((A@t-y)**2)/2), start,
                jac=lambda t: A.T@(A@t-y)/len(y), method="SLSQP",
                bounds=[(0, None) if j == shot and self.nonnegative_shot else (None, None) for j in range(len(v))],
                constraints=LinearConstraint(G, -angular, np.inf), options=dict(ftol=1e-11, maxiter=700))
            if np.min(angular+G@sol.x) < -1e-6: raise RuntimeError("Conditional positivity fit is infeasible")
            v = sol.x
        z[2*self.n:] = v
        return z


def starts(problem, prior, count, seed):
    base = np.array([v for c in problem.cases for v in prior[c["name"]]])
    seeds = [base]
    for d in (0., -2., 2., -5., 5.):
        v = base.copy(); v[::2] *= 1.07; v[1::2] = d; seeds.append(v)
    sampler = qmc.Sobol(2*problem.n, scramble=True, seed=seed)
    random = sampler.random_base2(int(np.ceil(np.log2(max(1, count-len(seeds))))))
    for row in random:
        v = row.copy(); v[::2] = .7+1.8*v[::2]; v[1::2] = -6+12*v[1::2]; seeds.append(v)
    return seeds[:count]


def fit_unrestricted(problem, prior, count, seed):
    found = []
    for i, b in enumerate(starts(problem, prior, count, seed)):
        z = problem.conditional(b)
        sol = least_squares(problem.residual, z, jac=problem.jacobian, bounds=(problem.lower, problem.upper),
            x_scale="jac", ftol=2e-11, xtol=2e-11, gtol=2e-9, max_nfev=2000)
        loss = float(np.sum(problem.residual(sol.x)**2))
        found.append(dict(z=sol.x, loss=loss, success=bool(sol.success), message=sol.message,
                          optimality=float(sol.optimality), evaluations=sol.nfev, start=i))
    found.sort(key=lambda v: v["loss"])
    return found[0], found


def refine_angular(problem, z):
    """Add the most violated dense-grid nodes to the nonlinear constraints."""
    values = problem.evaluate(z, angular=True, dense=True)[0]
    offset = 0; added = 0
    for i, c in enumerate(problem.cases):
        n = len(c["angular"]["shot"]); a = values[offset:offset+n]; offset += n
        bad = np.flatnonzero(a < -2e-8)
        if len(bad):
            worst = bad[np.argsort(a[bad])[:80]]
            before = len(problem.active[i]); problem.active[i] = np.union1d(problem.active[i], worst)
            added += len(problem.active[i])-before
    return added, float(np.min(values))


def fit_positive(problem, prior, best_unrestricted, count=10, seed=1951):
    seeds = [np.asarray(best_unrestricted["z"])[:2*problem.n], *starts(problem, prior, count-1, seed)]
    candidates = []
    for j, bs in enumerate(seeds):
        z = problem.conditional(bs, positive=True)
        for refinement in range(10):
            def objective(x):
                r = problem.residual(x); return float(r@r/(2*len(r)))
            def gradient(x): return problem.jacobian(x).T@problem.residual(x)/len(problem.y)
            sol = minimize(objective, z, jac=gradient, method="SLSQP",
                bounds=list(zip(problem.lower, problem.upper)),
                constraints={"type": "ineq", "fun": lambda x: problem.evaluate(x, angular=True)[0],
                             "jac": lambda x: problem.evaluate(x, angular=True)[1]},
                options=dict(ftol=2e-10, maxiter=1000))
            added, minimum = refine_angular(problem, sol.x)
            z = sol.x
            if not added: break
        feasible = minimum >= -2e-7 and np.all(z >= problem.lower-1e-8)
        if feasible:
            candidates.append(dict(z=z.copy(), loss=float(np.sum(problem.residual(z)**2)),
                success=bool(sol.success), message=sol.message, iterations=sol.nit,
                angular_minimum_over_PL=minimum, refinement=refinement, start=j))
    if not candidates: raise RuntimeError("No dense-grid-feasible positive-power bias fit")
    candidates.sort(key=lambda v: v["loss"])
    return candidates[0], candidates


def conditional_minimax(problem, bs, positive=False):
    z = np.zeros(problem.size); z[:2*problem.n] = bs
    base, J = problem.evaluate(z); M = J[:, 2*problem.n:]/problem.y[:, None]
    target = (problem.y-base)/problem.y
    A = [np.column_stack((M, -np.ones(len(target)))), np.column_stack((-M, -np.ones(len(target))))]
    y = [target, -target]
    if positive:
        angular, G = problem.evaluate(z, angular=True)
        A.append(np.column_stack((-G[:, 2*problem.n:], np.zeros(len(angular))))); y.append(angular)
    sol = linprog(np.r_[np.zeros(len(problem.free)), 1.], A_ub=np.vstack(A), b_ub=np.concatenate(y),
        bounds=[(float(lo), float(hi)) for lo, hi in zip(problem.lower[2*problem.n:], problem.upper[2*problem.n:])]+[(0., None)], method="highs")
    if not sol.success: raise RuntimeError("Conditional minimax LP failed: "+sol.message)
    z[2*problem.n:] = sol.x[:-1]
    return z, float(sol.x[-1])


def fit_minimax(problem, prior, best_ls, positive=False, count=6):
    """Best found nonlinear minimax; no global bound with free biases."""
    initial = np.asarray(best_ls["z"])[:2*problem.n]
    seeds = [initial]
    for factor, b2 in ((1.05, 0.), (.95, -2.), (1.08, 2.), (1., 5.)):
        b = initial.copy(); b[::2] *= factor; b[1::2] = b2; seeds.append(b)
    seeds += starts(problem, prior, count, 2783)
    candidates = []
    for j, bs in enumerate(seeds[:count]):
        z, worst = conditional_minimax(problem, bs, positive)
        x = np.r_[z, worst+1e-8]
        def constraints(v):
            p, J = problem.evaluate(v[:-1]); r = (p-problem.y)/problem.y
            value = [v[-1]-r, v[-1]+r]
            if positive: value.append(problem.evaluate(v[:-1], angular=True)[0])
            return np.concatenate(value)
        def jacobian(v):
            p, J = problem.evaluate(v[:-1]); D = J/problem.y[:, None]
            value = [np.column_stack((-D, np.ones(len(D)))), np.column_stack((D, np.ones(len(D))))]
            if positive:
                G = problem.evaluate(v[:-1], angular=True)[1]
                value.append(np.column_stack((G, np.zeros(len(G)))))
            return np.vstack(value)
        for refinement in range(10):
            sol = minimize(lambda v: v[-1], x, jac=lambda v: np.r_[np.zeros(problem.size), 1.],
                method="SLSQP", bounds=list(zip(np.r_[problem.lower, 0.], np.r_[problem.upper, np.inf])),
                constraints={"type": "ineq", "fun": constraints, "jac": jacobian},
                options=dict(ftol=2e-11, maxiter=1500))
            # Solve the linear subproblem exactly at the new biases.
            z, worst = conditional_minimax(problem, sol.x[:2*problem.n], positive)
            x = np.r_[z, worst+1e-9]
            added, amin = refine_angular(problem, z) if positive else (0, float("nan"))
            if not added: break
        feasible = (not positive or amin >= -2e-7) and np.all(z >= problem.lower-1e-8)
        if feasible:
            actual = float(np.max(np.abs((problem.evaluate(z)[0]-problem.y)/problem.y)))
            candidates.append(dict(z=z, loss=float(np.sum(problem.residual(z)**2)),
                best_found_worst_percent=100*actual, success=bool(sol.success), message=sol.message,
                iterations=sol.nit, angular_minimum_over_PL=amin if positive else None, start=j,
                global_optimality_proven=False))
    if not candidates: raise RuntimeError("No feasible nonlinear minimax solution")
    candidates.sort(key=lambda v: v["best_found_worst_percent"])
    return candidates[0], candidates


def metrics(problem, fit):
    pred, J = problem.evaluate(np.asarray(fit["z"]))
    theta = problem.theta(np.asarray(fit["z"]))
    values = {}; start = 0
    for i, c in enumerate(problem.cases):
        n = len(c["y"]); p = pred[start:start+n]; start += n
        b, d = fit["z"][2*i:2*i+2]
        values[c["name"]] = dict(biases=biases(b, d),
            **{f"P{ell}": dict(rms_percent=float(np.sqrt(np.mean((100*(p[j*len(c['q']):(j+1)*len(c['q'])]/item['reference']-1))**2))),
                max_absolute_percent=float(np.max(np.abs(100*(p[j*len(c['q']):(j+1)*len(c['q'])]/item['reference']-1)))))
               for j, (ell, item) in enumerate(zip((0, 2), c["layout"]))})
    singular = np.linalg.svd(J/problem.error[:, None], compute_uv=False)
    angular = problem.evaluate(np.asarray(fit["z"]), angular=True, dense=True)[0]
    return {**fit, "theta": theta, "nuisance": dict(zip(NAMES, TRANSFORM@theta)), "metrics": values,
        "weighted_rms_pixels": float(np.sqrt(np.mean(((pred-problem.y)/problem.error)**2))),
        "jacobian_singular_values": singular, "jacobian_condition_number": float(singular[0]/singular[-1]),
        "angular_minimum_over_PL": float(np.min(angular)), "angular_negative_grid_fraction": float(np.mean(angular < -1e-7)),
        "maximum_residual_percent": float(np.max(np.abs(100*(pred/problem.y-1))))}


def spectrum(model, b, d, theta, rate="fk"):
    p = model[f"base_{rate}"]@monomials(b, d)+model[f"eft_{rate}"]@theta[:3]
    p += theta[3]*(model[f"nlo_{rate}"]@np.array([1., b, b*b]))
    p[:, 0] += theta[4]
    return np.column_stack((model["k"], p))


def check_derivatives(problem, z):
    pred, J = problem.evaluate(z)
    approx = np.zeros_like(J)
    for j in range(problem.size):
        step = 2e-5*max(1., abs(z[j])); plus = z.copy(); minus = z.copy()
        plus[j] += step; minus[j] -= step
        approx[:, j] = (problem.evaluate(plus)[0]-problem.evaluate(minus)[0])/(2*step)
    error = float(np.max(np.abs(approx-J)/np.maximum(1., np.abs(J))))
    assert error < 5e-6, error
    return error


def native_check(paper, fkpt2, source, record, model, b, d, theta, threads, ir_settings=None):
    k, pk = np.loadtxt(record["input"], unpack=True)
    pars = {**record["common_parameters"], **record["gravity"][model], **biases(b, d),
            **dict(zip(NAMES, TRANSFORM@theta)), "alpha0shot": 1., "alpha2shot": 0.,
            "Nk": 21, "numberThreads": threads}
    result = fkpt2.compute(k, pk, parameters=pars)
    const = record["results"]["halos1"][model]["constants"]
    f0 = paper.reconstruct(result, pars, constants=const)[0]
    fk = paper.reconstruct(result, pars, rate="fk", constants=const, **(ir_settings or {}))[0]
    actual = result.multipoles.copy(); actual[:, 1:] += fk[:, 1:]-f0[:, 1:]
    cached = dict(np.load(source/f"{model}.npz"))
    pred = spectrum(cached, b, d, theta)[::15]
    np.testing.assert_allclose(actual[:, 0], pred[:, 0], rtol=2e-14, atol=0)
    error = float(np.max(np.abs(actual[:, 1:]-pred[:, 1:])/result.kfunctions[:, 27:28]))
    growth = float(np.max(np.abs(result.linear[:, 2:4]/cached["linear"][:, 2:4]-1)))
    assert error < 1e-6 and growth < 3e-12, (model, error, growth)
    return dict(max_multipole_error_relative_to_PL=error, max_growth_relative_change=growth,
                Nk=21, coevolution_biases=plain(biases(b, d)))


def save_csv(path, rows):
    with path.open("w") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)


def plot_results(paper, data, cases, models, out):
    plt = paper.plt
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "svg.fonttype": "none"})
    for policy in ("unrestricted", "nonnegative_power", "fixed_c4_control", "signed_shot_control"):
        if policy not in data["fits"]: continue
        control = policy in ("fixed_c4_control", "signed_shot_control")
        fig, axes = plt.subplots(2, 2, figsize=(12, 7.8), sharex=True)
        fig.subplots_adjust(left=.085, right=.98, bottom=.13, top=.79, hspace=.28, wspace=.24)
        fig.suptitle("Paper refits with free b₁ and b₂ and fixed gravity", x=.085, y=.97,
                     ha="left", fontsize=17, weight="bold")
        fig.text(.085, .92, "z = 0.5, Ωm = 0.30 | co-evolution for bs² and b3nl | 0.04 ≤ k ≤ 0.17 h/Mpc | f(k)-IR", fontsize=10)
        text = {"unrestricted": "All five EFT/shot coefficients free; Pshot ≥ 0",
                "nonnegative_power": "All five free; Pshot ≥ 0 and nonnegative angular power",
                "fixed_c4_control": "Control: α4 fixed; Pshot ≥ 0 and nonnegative angular power",
                "signed_shot_control": "Control: signed constant offset; nonnegative total angular power"}[policy]
        fig.text(.085, .875, text+". Solid: separate; dashed: shared EFT/shot vector.", fontsize=9)
        for j, halo in enumerate(("halos1", "halos2")):
            fits = data["fits"][policy][halo]
            for i, ell in enumerate((0, 2)):
                ax = axes[i, j]
                for name in MODELS:
                    if control and name != "SymmetronFull": continue
                    for group, ls in (("separate_"+name, "-"), ("all_three", "--")):
                        f = fits[group]; b = f["metrics"][name]["biases"]
                        table = spectrum(models[name], b["b1"], b["b2"], np.array(f["theta"]))
                        item = cases[halo][name]["layout"][i]; q = item["k"]
                        pred = q*np.interp(q, table[:, 0], table[:, i+1])
                        ax.plot(q, 100*(pred/item["reference"]-1), color=COLORS[name], ls=ls, lw=1.8,
                                label=LABELS[name] if ls == "-" else None)
                ax.axhline(0, color="gray", lw=.8); ax.set_xlim(.04, .17); ax.grid(alpha=.2)
                ax.set_title(f"{halo.capitalize()} · $P_{ell}$"); ax.set_ylabel("(fit / paper − 1) [%]")
                if i == 1: ax.set_xlabel(r"$k\ [h\,\mathrm{Mpc}^{-1}]$")
        fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="upper center", bbox_to_anchor=(.53, .85),
                   ncol=3, frameon=False)
        fig.text(.085, .035, "Each model has its own fitted biases, including in shared-EFT fits. Full and fast use the same published fast-Symmetron curve.", fontsize=8.3)
        fig.text(.085, .014, "Reference: arXiv:2506.09304v3, Fig. 6 (CC BY 4.0); digitized curves with correlated raster-reading errors.", fontsize=8.3)
        paper.save(fig, out, f"{policy}_residuals")

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 5.0), sharey=True)
    fig.subplots_adjust(left=.08, right=.98, bottom=.22, top=.79, wspace=.15)
    fig.suptitle("Sharing EFT and shot noise after freeing the biases", x=.08, y=.97,
                 ha="left", fontsize=16, weight="bold")
    fig.text(.08, .91, "Best found worst P0/P2 errors: nonlinear multistart search, not a proof of global optimality", fontsize=9.5)
    order = ("separate_F6", "separate_Symmetron", "separate_SymmetronFull", "fast_F6", "full_fast", "full_F6", "all_three")
    labels = ("F6", "Fast", "Full", "Fast + F6", "Full + fast", "Full + F6", "All three")
    for ax, halo in zip(axes, ("halos1", "halos2")):
        fits = data["fits"]["nonnegative_power"][halo]
        vals = [fits[n]["minimax"]["best_found_worst_percent"] for n in order]
        colors = [COLORS["F6"], COLORS["Symmetron"], COLORS["SymmetronFull"], "#8c939e", "#8c939e", "#8c939e", "#313b48"]
        bars = ax.bar(np.arange(len(vals)), vals, color=colors, width=.72); ax.bar_label(bars, fmt="%.2f", padding=3, fontsize=9)
        ax.set_xticks(np.arange(len(vals)), labels, rotation=35, ha="right"); ax.set_title(halo.capitalize())
        ax.set_ylim(0, max(vals)*1.18); ax.grid(axis="y", alpha=.2); ax.axhline(1, color="gray", ls=":", lw=1)
    axes[0].set_ylabel("Best found worst fractional residual [%]")
    fig.text(.08, .025, "Pshot ≥ 0 and nonnegative angular power. These descriptive errors are not statistical significance levels.", fontsize=9)
    paper.save(fig, out, "sharing_best_found_worst")


def write_report(data, out):
    lines = ["Free-bias Symmetron / F6 refits and nuisance sharing", "="*57, "",
        "Omega_m=.30, z=.5, fixed gravity and the existing CLASS spectrum.",
        "Symmetron: beta0=1, m0=1 h/Mpc, a_ssb=.5, screening=1; F6: |fR0|=1e-6.",
        "Fit P0/P2 on .04<=k<=.17 h/Mpc with the paper f(k)-IR convention.",
        "Each model has its OWN fitted b1,b2 even when EFT/shot coefficients are shared.",
        "bs2=-4(b1-1)/7 and b3nl=32(b1-1)/315 at every trial point.",
        "Shared within each halo bin: alpha0,alpha2,alpha4,ctilde,constant Pshot.",
        "No sharing across halo bins. No cosmology, normalization or gravity is fitted.",
        "alpha_i units=(Mpc/h)^2; ctilde is dimensionless with native sigma_v^4;",
        "Pshot units=(Mpc/h)^3. An invertible Legendre basis conditions the fit.", "",
        "The baseline enforces b1>=1e-6 and Pshot>=0, with no upper bias bounds",
        "and no bounds on b2 or counterterms. Initial points are numerical search",
        "seeds, not priors. A signed-offset control is retained because Pshot=0",
        "is active in the nonnegative-shot fits and the paper's shot subtraction is unknown.", "",
        "Templates are exact quadratic polynomials in b1,b2 under co-evolution;",
        "the ctilde response is quadratic in b1 and is updated throughout the fit.",
        "Full-minus-fast differences are also bias-dependent here. Their invariance",
        "under shared nuisances at identical fixed biases does not apply when the",
        "models fit different b1 values. Native reruns validate these polynomials.", "",
        "Reference: digitized Fig.6 of arXiv:2506.09304v3 (fast Symmetron). Full",
        "and fast are fitted to the SAME Symmetron curve, not independent datasets.",
        "The paper quotes Omega_m=.281; the requested .30 diagnostic is retained.",
        "Pixel-reading weights are correlated and are not a covariance. No likelihood,",
        "confidence interval or statistical rejection of nuisance sharing is reported.", "",
        "The nonlinear bias search uses multiple starts with analytic Jacobians.",
        "Unlike the preceding fixed-bias LP, free-bias minimax values are BEST FOUND",
        "local-search results. Conditional EFT optimization at fixed biases is linear",
        "or convex; this does not prove global optimality over the biases.", ""]
    for policy, halos in data["fits"].items():
        lines += ["", policy, "-"*len(policy), "halo    group                    model             b1        b2       RMS P0[%] RMS P2[%] max |P2|[%]"]
        for halo, groups in halos.items():
            for name, fit in groups.items():
                for model, metric in fit["metrics"].items():
                    b = metric["biases"]
                    lines.append(f"{halo:7} {name:24} {model:16} {b['b1']:9.5f} {b['b2']:9.5f} {metric['P0']['rms_percent']:10.3f} {metric['P2']['rms_percent']:10.3f} {metric['P2']['max_absolute_percent']:11.3f}")
            lines += ["", halo+": fitted alpha0 alpha2 alpha4 ctilde Pshot"]
            for name, fit in groups.items():
                lines.append(f"{name:24} "+" ".join(f"{fit['nuisance'][n]:15.7g}" for n in NAMES))
                if "minimax" in fit:
                    lines.append(f"  best-found worst error={fit['minimax']['best_found_worst_percent']:.5f}%; dense angular min/PL={fit['angular_minimum_over_PL']:.3e}")
    lines += ["", "Sharing assessment with nonnegative angular power", "-"*50]
    for halo, groups in data["fits"]["nonnegative_power"].items():
        for name in GROUPS:
            fit = groups[name]
            lines.append(f"{halo} {name}: weighted-square penalty versus separate fits={fit['sharing_penalty_percent']:.3f}%; best-found worst residual={fit['minimax']['best_found_worst_percent']:.3f}%.")
    lines += ["", "Checks and interpretation", "-"*26,
        f"Native validation: {len(data['native_validation'])} sparse reruns; maximum multipole error / PL={max(v['max_multipole_error_relative_to_PL'] for v in data['native_validation'].values()):.3e}.",
        f"Maximum native growth change={max(v['max_growth_relative_change'] for v in data['native_validation'].values()):.3e}.",
        "Positive-power fits are refined and checked on a 129x129 angular grid.",
        "The fixed-alpha4 control probes the weak direction left by the absence",
        "of reference P4. Large cancelling EFT values are curve-fitting coefficients,",
        "not physical parameter measurements or evidence of EFT validity.", "",
        "Results: fit_results.json; fitted_parameters.csv; primary_parameters.csv;",
        "curves.csv; P0/P2/P4 tables for every fit; residual and sharing PNG/SVGs.",
        "The preceding fixed-bias fits and four-model comparison are unchanged.", "",
        "Run: python3 examples/refit_symmetron_biases.py --stage all --threads 4"]
    (out/"fit_report.txt").write_text("\n".join(lines)+"\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-directory", type=Path, default=PROJECT/"Output_SymmetronFull_vs_fast_Om030_z05")
    parser.add_argument("--output", type=Path, default=PROJECT/"Output_Symmetron_bias_EFT_fits_Om030_z05")
    parser.add_argument("--backend-path", type=Path)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--starts", type=int, default=24)
    parser.add_argument("--stage", choices=("unrestricted", "all"), default="all")
    args = parser.parse_args()
    source, out = args.input_directory.resolve(), args.output.resolve()
    if source == out or source in out.parents or out in source.parents: parser.error("Use separate non-nested directories")
    out.mkdir(parents=True, exist_ok=True)
    sys.path.insert(0, str(args.backend_path.resolve() if args.backend_path else PROJECT/"python"))
    fkpt2 = importlib.import_module("fkpt2"); paper = importlib.import_module("reproduce_symmetron_paper")
    fixedfit = importlib.import_module("fit_symmetron_full_paper")
    record = json.loads((source/"comparison.json").read_text())
    assert record["cosmology"]["Om"] == .30 and digest(record["input"]) == record["input_sha256"]
    models = build_templates(paper, fixedfit, fkpt2, source, record, out, args.threads)
    rows = paper.read_rows(source/"published/figure6_absolute.csv")
    if args.starts < 6 or args.threads < 1: parser.error("Require at least six starts and positive threads")
    data = dict(cosmology=record["cosmology"], gravity=record["gravity"], fit_range=[.04, .17], samples=65,
        source_directory=str(source), input=record["input"], input_sha256=record["input_sha256"],
        source_metadata_sha256=digest(source/"comparison.json"), backend=str(fkpt2.__file__),
        backend_sha256=digest(fkpt2.__file__), source_sha256=digest(__file__),
        coevolution="bs2=-4*(b1-1)/7; b3nl=32*(b1-1)/315", primary_IR="fk",
        shared_parameters=NAMES, bias_bounds="b1>=1e-6; b2 unbounded; no upper bias bounds",
        nonlinear_global_optimality_proven=False, native_validation={}, derivative_checks={},
        fits={p: {} for p in ("unrestricted", "nonnegative_power", "fixed_c4_control", "signed_shot_control")})
    shutil.copy2(__file__, out/"script_at_compute.py")
    (out/"published").mkdir(exist_ok=True)
    for name in ("figure6_absolute.csv", "digitization.json"):
        shutil.copy2(source/"published"/name, out/"published"/name)
    all_cases = {}
    prototype = {**data, "fits": {}}
    for halo in ("halos1", "halos2"):
        cases = {m: data_case(paper, m, models[m], rows, halo, .04, .17, 65) for m in MODELS}
        all_cases[halo] = cases
        prior = {m: [record["nuisance"][halo]["b1"], record["nuisance"][halo]["b2"]] for m in MODELS}
        for policy in data["fits"]: data["fits"][policy][halo] = {}
        prototype["fits"][halo] = {}
        groups = {**{"separate_"+m: (m,) for m in MODELS}, **GROUPS}
        for name, names in groups.items():
            problem = Problem([cases[m] for m in names])
            best, found = fit_unrestricted(problem, prior, args.starts, 1701)
            result = metrics(problem, best); result["multistart"] = found
            data["fits"]["unrestricted"][halo][name] = result
            prototype["fits"][halo][name] = result
            print(halo, name, "loss", round(best["loss"], 5), "bias", best["z"][:2*len(names)],
                  "P2 RMS", {m: round(v["P2"]["rms_percent"], 5) for m, v in result["metrics"].items()}, flush=True)
            (out/"unrestricted_checkpoint.json").write_text(json.dumps(plain(prototype), indent=2)+"\n")
        if args.stage == "unrestricted": continue
        for name, names in groups.items():
            problem = Problem([cases[m] for m in names])
            un = data["fits"]["unrestricted"][halo][name]
            best, found = fit_positive(problem, prior, un, count=10)
            result = metrics(problem, best); result["multistart"] = found
            mm, mmfound = fit_minimax(problem, prior, best, positive=True, count=6)
            result["minimax"] = metrics(problem, mm); result["minimax"]["multistart"] = mmfound
            data["fits"]["nonnegative_power"][halo][name] = result
            data["derivative_checks"][halo+"/"+name] = check_derivatives(problem, np.asarray(result["z"]))
            print("positive", halo, name, "P2 RMS", {m: round(v["P2"]["rms_percent"], 4) for m, v in result["metrics"].items()},
                  "best-found worst [%]", round(mm["best_found_worst_percent"], 4), flush=True)
        # Stability controls fit their own independent biases too.
        for policy in ("fixed_c4_control", "signed_shot_control"):
            for name in ("separate_SymmetronFull", "all_three"):
                names = groups[name]
                fixed = record["nuisance"][halo]["alpha4"]*8/35 if policy == "fixed_c4_control" else None
                problem = Problem([cases[m] for m in names], fixed_c4=fixed,
                                  nonnegative_shot=policy != "signed_shot_control")
                un, starts_un = fit_unrestricted(problem, prior, args.starts, 1701)
                best, found = fit_positive(problem, prior, un, count=8)
                result = metrics(problem, best); result["multistart"] = found
                result["unrestricted_seed"] = metrics(problem, un)
                mm, mmfound = fit_minimax(problem, prior, best, positive=True, count=5)
                result["minimax"] = metrics(problem, mm); result["minimax"]["multistart"] = mmfound
                data["fits"][policy][halo][name] = result
                print(policy, halo, name, "P2 RMS", {m: round(v["P2"]["rms_percent"], 4) for m, v in result["metrics"].items()},
                      "Pshot", result["nuisance"]["pshotp"], flush=True)
        for policy in ("unrestricted", "nonnegative_power"):
            fits = data["fits"][policy][halo]
            for name, names in GROUPS.items():
                baseline = sum(fits["separate_"+m]["loss"] for m in names)
                fits[name]["sharing_penalty_percent"] = 100*(fits[name]["loss"]/baseline-1)
                assert fits[name]["loss"] >= baseline-1e-4, "Joint fit found a better separate basin; refine separate fits"
        # An independent Full run checks the exact polynomial representation
        # at each primary bias solution; gravity and growth must be unchanged.
        for policy, fits in data["fits"].items():
            for name, fit in fits[halo].items():
                for model, value in fit["metrics"].items():
                    if model == "SymmetronFull" and policy == "unrestricted" and name != "separate_SymmetronFull": continue
                    if policy in ("fixed_c4_control", "signed_shot_control") and name != "separate_SymmetronFull": continue
                    b = value["biases"]
                    key = "/".join((halo, policy, name, model))
                    data["native_validation"][key] = native_check(paper, fkpt2, out/"templates", record, model,
                        b["b1"], b["b2"], np.asarray(fit["theta"]), args.threads)
        fit = data["fits"]["nonnegative_power"][halo]["all_three"]["minimax"]
        value = fit["metrics"]["SymmetronFull"]["biases"]
        data["native_validation"][halo+"/minimax/Full"] = native_check(paper, fkpt2, out/"templates", record,
            "SymmetronFull", value["b1"], value["b2"], np.asarray(fit["theta"]), args.threads)
        (out/"fit_checkpoint.json").write_text(json.dumps(plain(data), indent=2)+"\n")
        print("Native bias/gravity checks passed:", halo, flush=True)
    (out/"unrestricted_fits.json").write_text(json.dumps(plain(prototype), indent=2)+"\n")
    if args.stage == "unrestricted": return
    params, primary, curves = [], [], []
    for policy, halos in data["fits"].items():
        for halo, groups in halos.items():
            for group, fit in groups.items():
                folder = out/policy/halo/group; folder.mkdir(parents=True, exist_ok=True)
                for model, metric in fit["metrics"].items():
                    b = metric["biases"]
                    row = dict(policy=policy, halo=halo, fit=group, model=model, **b, **fit["nuisance"])
                    params.append(row)
                    if policy == "nonnegative_power" and (group == "all_three" or group == "separate_"+model): primary.append(row)
                    table = spectrum(models[model], b["b1"], b["b2"], np.asarray(fit["theta"]))
                    np.savetxt(folder/f"{model}_multipoles.txt", table, fmt="%.15e", header="k P0 P2 P4")
                    if "minimax" in fit:
                        mm = fit["minimax"]; bm = mm["metrics"][model]["biases"]
                        np.savetxt(folder/f"{model}_best_found_minimax.txt", spectrum(models[model], bm["b1"], bm["b2"], np.asarray(mm["theta"])),
                                   fmt="%.15e", header="k P0 P2 P4")
                    for i, item in enumerate(all_cases[halo][model]["layout"]):
                        q = item["k"]; pred = q*np.interp(q, table[:, 0], table[:, i+1])
                        curves.extend(dict(policy=policy, halo=halo, fit=group, model=model,
                            ell=item["ell"], k=float(k), paper_kP=float(y), fit_kP=float(p), residual_percent=float(100*(p/y-1)))
                            for k, y, p in zip(q, item["reference"], pred))
    save_csv(out/"fitted_parameters.csv", params); save_csv(out/"primary_parameters.csv", primary); save_csv(out/"curves.csv", curves)
    data = plain(data)
    (out/"fit_results.json").write_text(json.dumps(data, indent=2)+"\n")
    plot_results(paper, data, all_cases, models, out); write_report(data, out)
    assert digest(source/"comparison.json") == data["source_metadata_sha256"]
    print("Saved free-bias refits and sharing tests in", out, flush=True)


if __name__ == "__main__": main()

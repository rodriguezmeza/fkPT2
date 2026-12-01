#!/usr/bin/env python3
"""Train a GSM emulator and compare MCMC fits to mock or measured survey data.

Run from any directory after `make fkpt2py`:
    python /path/to/fkPT2/examples/gsm_emulator_mcmc/run.py

Requires NumPy and Matplotlib. The sampler is included. Use --cosmology with
native CLASS or classy to fit cosmology as well as bias/EFT parameters. Direct
proposals run fresh CLASS + GSM; fixed-spectrum fits need no CLASS. See the
adjacent configurations and docs/fkpt2-emulator.md.
"""
from __future__ import annotations

import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import os
import multiprocessing
from pathlib import Path
import platform
import sys
import time

import numpy as np

PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT / "python"))
EXAMPLE_SOURCE = Path(__file__).read_text()


def within_bounds(theta, bounds):
    return (np.all(np.isfinite(theta)) and np.all(theta >= bounds[:, 0])
            and np.all(theta <= bounds[:, 1]))


class SamplerCoordinates:
    """Optional log coordinates with the exact density Jacobian."""
    def __init__(self, names, transforms=None):
        self.transforms = []
        for name, kind in (transforms or {}).items():
            if name not in names or kind not in ('log', 'log1p'):
                raise ValueError('Sampler transforms must name fitted parameters and use log or log1p')
            self.transforms.append((list(names).index(name), 1. if kind == 'log1p' else 0.))

    def encode(self, physical):
        result = np.array(physical, dtype=float, copy=True)
        for j, offset in self.transforms:
            if np.any(result[...,j]+offset <= 0):
                raise ValueError('Log sampler coordinates require positive parameter plus offset')
            result[...,j] = np.log(result[...,j]+offset)
        return result

    def decode(self, coordinates):
        result = np.array(coordinates, dtype=float, copy=True)
        with np.errstate(over='ignore'):
            for j, offset in self.transforms: result[...,j] = np.exp(result[...,j])-offset
        return result

    def log_jacobian(self, coordinates):
        return float(sum(coordinates[j] for j, _ in self.transforms))


class CoordinateLikelihood:
    def __init__(self, likelihood, coordinates):
        self.likelihood, self.coordinates = likelihood, coordinates

    @property
    def evaluations(self):
        return getattr(self.likelihood, 'evaluations', 0)

    def __call__(self, point):
        return self.likelihood(self.coordinates.decode(point))+self.coordinates.log_jacobian(point)


class DirectGSM:
    """Fresh CLASS + GSM, or a resident fixed spectrum followed by native GSM."""
    def __init__(self, design):
        import fkpt2
        self.fkpt2 = fkpt2
        self.names = tuple(design["parameters"])
        self.bounds = np.asarray(list(design["parameters"].values()), dtype=float)
        self.s = np.linspace(*design["s_range"], design["ns"])
        self.ells = tuple(design["ells"])
        self.cosmology = dict(design['class']) if 'class' in design else None
        if self.cosmology is None:
            spectrum = np.loadtxt(design["spectrum"], usecols=(0, 1))
            self.k, self.pk = np.ascontiguousarray(spectrum.T)
        self.settings = dict(design["fixed"], gsm=True, smin=self.s[0], smax=self.s[-1], Ns=len(self.s))
        self.evaluations = 0

    def predict(self, theta):
        theta = np.asarray(theta, dtype=float)
        if theta.shape != (len(self.names),) or not within_bounds(theta, self.bounds):
            raise ValueError("Direct GSM point is outside the declared parameter box")
        settings = dict(self.settings)
        cosmology = dict(self.cosmology) if self.cosmology is not None else None
        for name, value in zip(self.names, theta):
            if name.startswith('class.'):
                if cosmology is None:
                    raise ValueError('CLASS parameters require a CLASS spectrum source')
                cosmology[name[6:]] = float(value)
            else:
                settings[name] = float(value)
        if cosmology is not None:
            from fkpt2_emulator import compute_gsm_from_class
            result = compute_gsm_from_class(cosmology, settings.get('zout', .5), settings)
        else:
            result = self.fkpt2.compute(self.k, self.pk, parameters=settings)
        self.evaluations += 1
        if result.gsm is None or not np.allclose(result.gsm[:, 0], self.s, rtol=1e-14, atol=0):
            raise RuntimeError("Direct GSM returned a different separation grid")
        return result.gsm[:, [1+ell//2 for ell in self.ells]].T.ravel()


class DirectLikelihood:
    """Same fixed covariance and uniform box prior as Emulator.likelihood."""
    def __init__(self, direct, data, covariance):
        self.direct = direct
        self.data = np.array(data, copy=True)
        self.lower = np.linalg.cholesky(covariance)

    @property
    def evaluations(self):
        return self.direct.evaluations

    def __call__(self, theta):
        if not within_bounds(theta, self.direct.bounds):
            return -np.inf
        residual = self.data - self.direct.predict(theta)
        whitened = np.linalg.solve(self.lower, residual)
        return float(-0.5 * whitened @ whitened)


_WORKER_LIKELIHOOD = None


def initialize_worker(module_dir, method, design, model, data, covariance, observation_specification=None,
                      likelihood_specification=None, priors=None, inference_parameters=None, emulate_observed=False,
                      trust_region=None, sampler_transforms=None):
    """Spawn independent native workspaces; Cython model handles are not pickled."""
    global _WORKER_LIKELIHOOD
    sys.path.insert(0, module_dir)
    if observation_specification is not None:
        from fkpt2_observation import SurveyObservation, ObservedModel, ObservedLikelihood, HybridModel
        full_design = dict(design, parameters=inference_parameters or design['parameters'])
        operator = SurveyObservation(full_design, observation_specification)
        if method == 'direct':
            observed = ObservedModel(DirectGSM(full_design), operator)
        else:
            import fkpt2
            raw = fkpt2.Emulator(model)
            observed = raw if emulate_observed else ObservedModel(raw, operator)
            if inference_parameters is not None:
                observed = HybridModel(observed, ObservedModel(DirectGSM(full_design), operator),
                    np.asarray(list(inference_parameters.values())), trust_region)
        _WORKER_LIKELIHOOD = ObservedLikelihood(observed, data, covariance,
                                             likelihood_specification, priors)
    elif method == 'direct':
        _WORKER_LIKELIHOOD = DirectLikelihood(DirectGSM(design), data, covariance)
    else:
        import fkpt2
        _WORKER_LIKELIHOOD = fkpt2.Emulator(model).likelihood(data, covariance)
    if sampler_transforms:
        _WORKER_LIKELIHOOD = CoordinateLikelihood(_WORKER_LIKELIHOOD,
            SamplerCoordinates(tuple(design['parameters']), sampler_transforms))


def worker_probability(theta):
    before = getattr(_WORKER_LIKELIHOOD, 'evaluations', 0)
    probability = _WORKER_LIKELIHOOD(theta)
    return probability, getattr(_WORKER_LIKELIHOOD, 'evaluations', 0)-before


def worker_chain(task):
    """Advance one complete independent chain without a cross-chain barrier."""
    index, initial, proposal, steps, seed, method = task
    before = getattr(_WORKER_LIKELIHOOD, 'evaluations', 0)
    def progress(step, elapsed):
        if step % 500 == 0 or step == steps:
            print(f'  {method} chain {index+1}: {step}/{steps}, {elapsed:.1f}s', flush=True)
    chain, logp, acceptance = metropolis(_WORKER_LIKELIHOOD, initial[None, :], proposal,
                                        steps=steps, seed=seed+index, progress=progress)
    calls = getattr(_WORKER_LIKELIHOOD, 'evaluations', 0)-before
    return chain[0], logp[0], acceptance[0], calls


class ParallelLikelihood:
    """Ordered evaluation of independent chains with identical parallelism in both fits."""
    def __init__(self, pool, bounds):
        self.pool = pool
        self.bounds = bounds
        self.evaluations = 0
        self.solver_evaluations = 0

    def __call__(self, points):
        result = list(self.pool.map(worker_probability, points))
        self.solver_evaluations += int(sum(v[1] for v in result))
        self.evaluations += int(sum(within_bounds(p, self.bounds) for p in points))
        return np.asarray([v[0] for v in result])


def metropolis(log_probability, initial, proposal, *, steps, seed, progress=None, evaluate_batch=None,
               rng_state=None, initial_log_probability=None, return_state=False):
    """Independent random-walk chains with a fixed symmetric Gaussian proposal.

    Rejections repeat the current state. The proposal is never clipped or
    reflected at a bound, and cached current probabilities avoid duplicate
    solver work. Both fits use the same initial states, seed and proposal.
    """
    position = np.array(initial, dtype=float, copy=True)
    if position.ndim != 2 or steps < 1:
        raise ValueError("Expected (chains, parameters) initial states and positive steps")
    chains, dimensions = position.shape
    factor = np.linalg.cholesky(proposal)
    if factor.shape != (dimensions, dimensions):
        raise ValueError("Invalid proposal covariance")
    rng = np.random.default_rng(seed)
    if rng_state is not None:
        rng.bit_generator.state = rng_state
    evaluate = evaluate_batch if evaluate_batch is not None else lambda points: np.array([log_probability(p) for p in points])
    logp = np.asarray(evaluate(position) if initial_log_probability is None else initial_log_probability,
                      dtype=float).copy()
    if logp.shape != (chains,):
        raise ValueError('Initial log probabilities must have one entry per chain')
    if not np.all(np.isfinite(logp)):
        raise ValueError("Initial chain positions must have finite log probability")
    draws = np.empty((chains, steps, dimensions))
    probabilities = np.empty((chains, steps))
    accepted = np.zeros(chains, dtype=int)
    start = time.perf_counter()
    for step in range(steps):
        candidates = position + rng.normal(size=position.shape) @ factor.T
        log_uniform = np.log(rng.random(chains))
        trials = evaluate(candidates)
        for chain, (candidate, trial) in enumerate(zip(candidates, trials)):
            if np.isnan(trial) or trial == np.inf:
                raise ValueError("Likelihood returned an invalid log probability")
            if log_uniform[chain] < trial-logp[chain]:
                position[chain], logp[chain] = candidate, trial
                accepted[chain] += 1
        draws[:, step], probabilities[:, step] = position, logp
        if progress and ((step+1) % 50 == 0 or step+1 == steps):
            progress(step+1, time.perf_counter()-start)
    result = (draws, probabilities, accepted/steps)
    if return_state:
        return (*result, {'position':position, 'log_probability':logp,
                          'rng_state':rng.bit_generator.state, 'accepted':accepted})
    return result


def chain_diagnostics(draws):
    """Classical split R-hat and multi-chain initial-monotone-sequence ESS.

    These are unranked diagnostics, not rank-normalized/folded R-hat or bulk/
    tail ESS. See https://mc-stan.org/docs/2_31/reference-manual/effective-sample-size.html
    and the adjacent documentation for their practical limits.
    """
    m, n, d = draws.shape
    if m < 2 or n < 8 or not np.all(np.isfinite(draws)):
        raise ValueError("Diagnostics need >=2 chains with >=8 finite retained draws")
    half = n//2
    split = np.concatenate([draws[:, :half], draws[:, -half:]], axis=0)
    m, n, d = split.shape
    means = split.mean(axis=1)
    within = split.var(axis=1, ddof=1).mean(axis=0)
    between = n*means.var(axis=0, ddof=1)
    variance = (n-1)/n*within + between/n
    rhat, ess = [], []
    for j in range(d):
        if within[j] <= 0 or variance[j] <= 0:
            rhat.append(None)
            ess.append(0.0)
            continue
        rhat.append(float(np.sqrt(variance[j]/within[j])))
        centered = split[:, :, j]-means[:, j, None]
        fft = np.fft.rfft(centered, n=2*n, axis=1)
        autocov = np.fft.irfft(fft*np.conj(fft), n=2*n, axis=1)[:, :n]/n
        rho = 1-(within[j]-autocov.mean(axis=0))/variance[j]
        rho[0] = 1.0
        pairs = []
        for lag in range(0, n-1, 2):
            pair = float(rho[lag]+rho[lag+1])
            if pair <= 0:
                break
            pairs.append(min(pair, pairs[-1]) if pairs else pair)
        tau = max(1.0, -1+2*sum(pairs))
        ess.append(float(min(m*n, m*n/tau)))
    return rhat, ess


def summarize(draws, burn, names, truth=None):
    retained = draws[:, burn:]
    flat = retained.reshape((-1, len(names)))
    quantiles = np.quantile(flat, [.16, .5, .84], axis=0)
    std = flat.std(axis=0, ddof=1)
    rhat, ess = chain_diagnostics(retained)
    result = {}
    for j, name in enumerate(names):
        result[name] = {"truth": float(truth[j]) if truth is not None else None, "mean": float(flat[:, j].mean()),
            "median": float(quantiles[1, j]), "q16": float(quantiles[0, j]), "q84": float(quantiles[2, j]),
            "std": float(std[j]), "split_rhat": rhat[j], "ess": ess[j],
            "mean_mcse": float(std[j]/np.sqrt(ess[j])) if ess[j] else None,
            "truth_in_68_percent_interval": bool(quantiles[0, j] <= truth[j] <= quantiles[2, j]) if truth is not None else None}
    return result


def proposal_covariance(emulator, covariance, priors=None):
    """Choose one shared proposal from the surrogate Jacobian at the prior center."""
    center = emulator.bounds.mean(axis=1)
    width = np.diff(emulator.bounds, axis=1)[:, 0]
    jacobian = []
    for j in range(len(center)):
        delta = np.zeros_like(center)
        delta[j] = 0.001*width[j]
        # Unit-box coordinates avoid ill-conditioned Fisher matrices when
        # parameters include tiny amplitudes such as A_s ~ 2e-9.
        jacobian.append((emulator.predict(center+delta)-emulator.predict(center-delta))/.002)
    whitened = np.linalg.solve(np.linalg.cholesky(covariance), np.array(jacobian).T)
    precision = whitened.T @ whitened + 12*np.eye(len(center))
    for name, prior in (priors or {}).items():
        if prior['kind'] == 'gaussian':
            j = list(emulator.parameter_names).index(name)
            precision[j, j] += (width[j]/prior['sigma'])**2
    unit_covariance = 2.38**2/len(center)*np.linalg.solve(precision, np.eye(len(center)))
    covariance = unit_covariance*width[:, None]*width[None, :]
    return (covariance+covariance.T)/2


def benchmark(likelihood, points):
    elapsed, values = [], []
    # An untimed warm-up removes first-call initialization from both methods.
    likelihood(points[0])
    for point in points:
        start = time.perf_counter()
        values.append(likelihood(point))
        elapsed.append(time.perf_counter()-start)
    return {"evaluations": len(points), "median_seconds": float(np.median(elapsed)),
            "total_seconds": float(sum(elapsed))}, np.asarray(values)


def plots(output, direct_draws, emulator_draws, report, observation, predictions):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                         "figure.dpi": 130, "savefig.dpi": 180})
    names = report["parameter_names"]
    labels = {"clpt_b1": r"Lagrangian bias $b_1$", "s2eft": r"$\sigma^2_{\rm EFT}$ $[(\mathrm{Mpc}/h)^2]$",
              "class.h": r"$h$", "class.omega_cdm": r"$\omega_{\rm cdm}$",
              "class.omega_b": r"$\omega_b$", "class.A_s": r"$A_s$", "class.n_s": r"$n_s$"}
    colors = {"Direct GSM": "#235a81", "C emulator": "#d77b21"}
    burn = report["configuration"]["mcmc"]["burn"]
    has_truth = report['truth'] is not None
    is_fixture = (report.get('survey_data') or {}).get('metadata', {}).get('measurement_type') == 'validation_fixture'
    def save_plot(fig, filename):
        if is_fixture:
            title = fig._suptitle.get_text() if fig._suptitle is not None else ''
            fig.suptitle('SYNTHETIC SOFTWARE TEST (not survey inference)\n'+title, fontsize=10)
        fig.savefig(output/filename)
    arrays = {"Direct GSM": direct_draws, "C emulator": emulator_draws}
    fig, axes = plt.subplots(len(names), len(names), figsize=(max(8, 2.8*len(names)), max(7, 2.6*len(names))),
                             squeeze=False, constrained_layout=True)
    for row, name in enumerate(names):
        for col in range(len(names)):
            ax = axes[row, col]
            if col > row:
                ax.axis("off")
                if row == 0 and col == 1:
                    lines = ["Same data, covariance and priors", "",
                        f"MCMC speedup: {report['runtime']['mcmc_speedup']:.0f}x",
                        f"Preparation: {report['runtime']['preparation_seconds']:.1f} s", "",
                        "Dashed lines: injected values" if has_truth else "External input; no known truth", "Shaded: posterior draws"]
                    ax.text(.02, .92, "\n".join(lines), transform=ax.transAxes, va="top", fontsize=10)
                continue
            for method, draws in arrays.items():
                flat = draws[:, burn:].reshape((-1, len(names)))
                if row == col:
                    bins = np.linspace(min(report['posterior'][k][name]['q16'] for k in ('direct','emulator'))-
                                       3*report['posterior']['direct'][name]['std'],
                                       max(report['posterior'][k][name]['q84'] for k in ('direct','emulator'))+
                                       3*report['posterior']['direct'][name]['std'], 45)
                    ax.hist(flat[:, row], bins=bins, density=True, histtype="stepfilled", alpha=.18, color=colors[method])
                    ax.hist(flat[:, row], bins=bins, density=True, histtype="step", linewidth=1.6, color=colors[method], label=method)
                else:
                    ax.scatter(flat[::max(1, len(flat)//500), col], flat[::max(1, len(flat)//500), row],
                               s=6, alpha=.18, color=colors[method], label=method)
            if row == col:
                if has_truth: ax.axvline(report['truth'][row], color="#333333", lw=1, ls="--")
                ax.set_ylabel("Posterior density")
                if row == 0 and len(names) <= 2: ax.legend(frameon=False, fontsize=9)
            else:
                if has_truth: ax.plot(report['truth'][col], report['truth'][row], "+", color="#222222", ms=12, mew=2)
                ax.set_ylabel(labels.get(name, name))
            ax.set_xlabel(labels.get(names[col], names[col]))
    if len(names) > 2:
        handles, legend_labels = axes[0, 0].get_legend_handles_labels()
        fig.legend(handles, legend_labels, loc='upper right', bbox_to_anchor=(.985, .94), frameon=False)
    source = ('CLASS + AP + survey window' if 'observation_operator' in report['configuration'] else
              'CLASS cosmology' if 'class' in report['configuration']['design'] else 'fixed cosmology')
    noise = (report['survey_data']['metadata']['label'] if not has_truth else
             'noisy mock data' if report['configuration']['observation']['add_noise'] else 'mean mock data')
    fig.suptitle(f"GSM parameter {'recovery' if has_truth else 'constraints'} | {source}, {noise}", fontsize=13)
    save_plot(fig, 'posterior_comparison.png')
    plt.close(fig)

    fig, axes = plt.subplots(2, len(names), figsize=(max(10, 3.5*len(names)), 5.5), squeeze=False, constrained_layout=True)
    for row, (method, draws) in enumerate(arrays.items()):
        for j, name in enumerate(names):
            ax = axes[row, j]
            for chain in draws:
                ax.plot(chain[:, j], alpha=.7, lw=.6)
            ax.axvspan(0, burn, color="gray", alpha=.12)
            if has_truth: ax.axhline(report['truth'][j], color="#222222", ls="--", lw=1)
            ax.set(xlabel="MCMC step", ylabel=labels.get(name, name), title=method)
    fig.suptitle("Independent chains | shaded steps discarded as burn-in", fontsize=12)
    save_plot(fig, 'chains.png')
    plt.close(fig)

    s, ells = observation['s'], observation['ells']
    observed_frame = 'observation_operator' in report['configuration']
    separation_label = r'$s_{\rm fid}$ [Mpc/$h_{\rm fid}$]' if observed_frame else r'$s$ [Mpc/$h$]'
    separation_unit = r'(\mathrm{Mpc}/h_{\rm fid})^2' if observed_frame else r'(\mathrm{Mpc}/h)^2'
    fig, axes = plt.subplots(1, len(ells), figsize=(11, 3.5), squeeze=False, constrained_layout=True)
    for i, ell in enumerate(ells):
        ax = axes[0, i]
        indices = slice(i*len(s), (i+1)*len(s))
        scale = s*s
        ax.errorbar(s, scale*observation['data'][indices], yerr=scale*np.sqrt(np.diag(observation['covariance']))[indices],
                    fmt="o", color="#252525", ms=4, capsize=3, label="Mock data" if has_truth else "Validation input" if is_fixture else "Survey data")
        if has_truth: ax.plot(s, scale*observation['mean'][indices], color="#666666", ls=":", label="Injected GSM")
        for method, vector in predictions.items():
            ax.plot(s, scale*vector[indices], color=colors[method], lw=1.7, label=method+" median")
        ax.set(xlabel=separation_label, ylabel=rf'$s^2\xi_{ell}(s)$ $[{separation_unit}]$', title=rf'$\ell={ell}$')
        if i == 0: ax.legend(frameon=False, fontsize=8)
    fig.suptitle("Both fits use the same covariance (error bars show its diagonal)", fontsize=12)
    save_plot(fig, 'multipoles.png')
    plt.close(fig)

    if 'stages' in observation:
        fig, axes = plt.subplots(1, len(ells), figsize=(11, 3.5), squeeze=False, constrained_layout=True)
        for i, ell in enumerate(ells):
            ax = axes[0, i]
            section = slice(i*len(s), (i+1)*len(s))
            for label, vector in observation['stages'].items():
                ax.plot(s, s*s*vector[section], label=label, marker='o', ms=3)
            ax.set(xlabel=separation_label, ylabel=rf'$s^2\xi_{ell}$ $[{separation_unit}]$', title=rf'$\ell={ell}$')
            if i == 0: ax.legend(frameon=False, fontsize=8)
        fig.suptitle('Corrections at the '+('injected' if has_truth else 'validation')+' cosmology | same true GSM multipoles', fontsize=12)
        save_plot(fig, 'observation_corrections.png')
        plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(11, 3.5), constrained_layout=True)
    timing = report['runtime']
    values = [[timing['direct_likelihood']['median_seconds']*1e6, timing['emulator_likelihood']['median_seconds']*1e6],
              [timing['direct_mcmc_seconds'], timing['emulator_mcmc_seconds']],
              [timing['direct_mcmc_seconds'], timing['preparation_seconds']+timing['emulator_mcmc_seconds']]]
    for ax, y, title, unit in zip(axes, values, ['One likelihood', 'MCMC sampling only', 'One fit including preparation'],
                                 ['microseconds', 'seconds', 'seconds']):
        ax.bar(["Direct", "Emulator"], y, color=list(colors.values()), width=.6)
        ax.set_yscale("log")
        ax.set(title=title, ylabel=unit+" (log scale)")
        for j, value in enumerate(y):
            ax.text(j, value*1.2, f"{value:.3g}", ha="center", va="bottom", fontsize=9)
        ax.set_ylim(min(y)/2, max(y)*4)
    save_plot(fig, 'runtime_comparison.png')
    plt.close(fig)


def run(config, output):
    import fkpt2
    from fkpt2_emulator import generate_dataset, train_dataset
    required = {"emulator", "gsm", "clpt"}
    if not required <= set(fkpt2.available_addons()):
        raise ValueError("Build with ADDONSON=1 EMULATORON=1 GSMON=1 CLPTON=1")
    # Import before expensive work so a missing plotting dependency fails early.
    output.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault('MPLCONFIGDIR', str(output/'.matplotlib'))
    import matplotlib
    names = tuple(config['design']['parameters'])
    inference_parameters = config.get('inference_parameters')
    if inference_parameters is not None and list(inference_parameters) != list(names):
        raise ValueError('Inference and training parameter names/order must match')
    full_design = dict(config['design'], parameters=inference_parameters or config['design']['parameters'])
    bounds = np.asarray(list(full_design['parameters'].values()), dtype=float)
    measured = 'survey_data' in config
    if measured and ('truth' in config or 'observation' in config):
        raise ValueError('Survey data mode must not contain mock truth or mock observation settings')
    truth = None if measured else np.array([config['truth'][n] for n in names], dtype=float)
    reference = np.asarray(config.get('validation_theta', bounds.mean(axis=1))) if truth is None else truth
    options = config['mcmc']
    workers = int(options.get('workers', 1))
    schedule = options.get('schedule', 'synchronized')
    if schedule not in ('synchronized', 'independent_chains'):
        raise ValueError('MCMC schedule must be synchronized or independent_chains')
    transforms = options.get('transforms', {})
    if transforms and (schedule != 'independent_chains' or 'proposal' not in options):
        raise ValueError('Transformed sampling requires independent_chains and a proposal in those coordinates')
    coordinates = SamplerCoordinates(names, transforms)
    if (not within_bounds(reference, bounds) or options['chains'] < 2 or options['burn'] < 0 or
        options['steps']-options['burn'] < 8 or not 1 <= workers <= options['chains']):
        raise ValueError("Truth must lie in the prior box; use >=2 chains and >=8 draws after burn-in")
    cosmological = 'class' in config['design']
    if cosmological == ('spectrum' in config['design']):
        raise ValueError('Choose exactly one spectrum source: class or spectrum')
    if cosmological:
        threads = int(config.get('class_threads', 1))
        if threads < 1:
            raise ValueError('class_threads must be positive')
        os.environ['OMP_NUM_THREADS'] = str(threads)
    if min(config['benchmark'][k] for k in ('direct_evaluations','emulator_evaluations')) < 1:
        raise ValueError("Benchmark evaluation counts must be positive")
    output.mkdir(parents=True, exist_ok=True)
    start_all = time.perf_counter()
    (output/'configuration.json').write_text(json.dumps(config, indent=2, allow_nan=False))
    operator = None
    operator_setup_seconds = 0.
    operator_specification = config.get('observation_operator')
    if operator_specification is not None:
        from fkpt2_observation import SurveyObservation, ObservedModel, ObservedLikelihood, HybridModel
        started = time.perf_counter()
        operator = SurveyObservation(full_design, operator_specification)
        operator_setup_seconds = time.perf_counter()-started
    survey = None
    likelihood_specification = None
    priors = config.get('priors', {})
    if measured:
        from fkpt2_survey_data import SurveyData
        if operator is None:
            raise ValueError('Survey fits require an explicit observation operator')
        started = time.perf_counter()
        survey = SurveyData(config['survey_data'])
        survey.validate_operator(operator)
        likelihood_specification = config['survey_data']['likelihood']
        from fkpt2_survey_data import gaussian_log_prior
        gaussian_log_prior(reference, list(names), priors)
        operator_setup_seconds += time.perf_counter()-started
    training = dict(config['training'])
    samples = training.pop('samples')
    reused_targets = 0
    if (output/'training.npz').exists():
        with np.load(output/'training.npz', allow_pickle=False) as old:
            reused_targets = len(old['y'])
    started = time.perf_counter()
    generate_dataset(config['design'], output/'training.npz', samples=samples, seed=training['seed'],
                     workers=config.get('generation_workers', 1))
    training_file = output/'training.npz'
    emulate_observed = bool(config.get('emulate_observed', False))
    if emulate_observed:
        if operator is None: raise ValueError('Observed-vector emulation requires its fixed survey operator')
        with np.load(training_file, allow_pickle=False) as d:
            arrays = {key:d[key] for key in d.files}
        arrays['y'] = np.array([operator.apply(y, x) for y, x in zip(arrays['y'], arrays['X'])])
        arrays['s'], arrays['ells'] = operator.s, operator.ells
        metadata = json.loads(str(arrays['metadata']))
        metadata.update(ap_in_training=True, observation_operator=operator.describe(), output_frame='observed')
        arrays['metadata'] = json.dumps(metadata, allow_nan=False)
        training_file = output/'training_observed.npz'
        np.savez_compressed(training_file, **arrays)
    generation_seconds = time.perf_counter()-started
    started = time.perf_counter()
    train_dataset(training_file, output/'gsm.fkem', **training)
    training_seconds = time.perf_counter()-started
    started = time.perf_counter()
    emulator = fkpt2.Emulator(output/'gsm.fkem')
    if emulator.parameter_names != names:
        raise RuntimeError("Emulator parameter order differs from the requested fit")
    load_seconds = time.perf_counter()-started
    direct = DirectGSM(full_design)
    if operator_specification is not None:
        started = time.perf_counter()
        operator.save(output/'observation_operator.npz', reference, 'validation' if measured else 'truth')
        emu_model = emulator if emulate_observed else ObservedModel(emulator, operator)
        direct_model = ObservedModel(direct, operator)
        if inference_parameters is not None:
            emu_model = HybridModel(emu_model, direct_model, bounds, config.get('emulator_trust_region'))
        data_s, data_ells = (survey.s, survey.ells) if measured else (operator.s, operator.ells)
        operator_setup_seconds += time.perf_counter()-started
    else:
        emu_model, direct_model = emulator, direct
        data_s, data_ells = direct.s, direct.ells
    raw_mean = direct.predict(reference)  # Validation prediction; never substituted for measured data.
    mean = operator.apply(raw_mean, reference) if operator is not None else raw_mean
    if measured:
        data, covariance = survey.data, survey.covariance
    else:
        observation = config['observation']
        fraction, floor, rho = (observation[k] for k in ('fractional_error', 'absolute_error_floor', 'correlation'))
        if fraction <= 0 or floor <= 0 or not 0 <= rho < 1:
            raise ValueError("Require positive observation errors and 0 <= correlation < 1")
        errors = np.maximum(fraction*np.abs(mean), floor)
        indices = np.arange(len(mean))
        covariance = errors[:, None]*errors[None, :]*rho**np.abs(indices[:, None]-indices[None, :])
        lower = np.linalg.cholesky(covariance)
        noise = lower @ np.random.default_rng(observation['seed']).normal(size=len(mean)) if observation['add_noise'] else np.zeros_like(mean)
        data = mean+noise
    lower = np.linalg.cholesky(covariance)
    observation_arrays = dict(data=data, covariance=covariance, parameter_names=names, s=data_s, ells=data_ells,
                              reference_model=mean, validation_theta=reference, raw_s=direct.s, raw_ells=direct.ells)
    if not measured: observation_arrays.update(mean=mean, truth=truth, raw_mean=raw_mean)
    np.savez_compressed(output/'observation.npz', **observation_arrays)
    if operator is None:
        emu_likelihood = emulator.likelihood(data, covariance)
        direct_likelihood = DirectLikelihood(direct, data, covariance)
    else:
        emu_likelihood = ObservedLikelihood(emu_model, data, covariance, likelihood_specification, priors)
        direct_likelihood = ObservedLikelihood(direct_model, data, covariance, likelihood_specification, priors)
    with np.load(output/'gsm.test.npz', allow_pickle=False) as test:
        heldout_prediction = emulator.predict(test['X'])
        heldout_residual = (np.array([operator.apply(p, theta)-operator.apply(y, theta)
            for p, y, theta in zip(heldout_prediction, test['truth'], test['X'])])
            if operator is not None and not emulate_observed else heldout_prediction-test['truth'])
        whitened = np.linalg.solve(lower, heldout_residual.T).T
        heldout_chi2 = np.sum(whitened**2, axis=1)
    accuracy = {"heldout_samples": len(heldout_chi2), "heldout_mean_delta_chi2": float(heldout_chi2.mean()),
                "heldout_max_delta_chi2": float(heldout_chi2.max()),
                "heldout_max_absolute_error": float(np.max(np.abs(heldout_residual))),
                "reference_delta_chi2": float(np.sum(np.linalg.solve(lower, emu_model.predict(reference)-mean)**2))}
    if not measured: accuracy['truth_delta_chi2'] = accuracy['reference_delta_chi2']
    operator_checks, correction_stages = {}, None
    operator_validation_seconds = 0.
    if operator is not None:
        started = time.perf_counter()
        correction_stages = {'Uncorrected, binned': operator.apply(raw_mean, reference, ap=False, window=False),
                             'AP only': operator.apply(raw_mean, reference, window=False),
                             'AP + window': mean}
        difference_chi2 = lambda a, b: float(np.sum(np.linalg.solve(lower, a-b)**2))
        refined_specification = json.loads(json.dumps(operator_specification))
        refined_specification.update(angular_points=2*operator.angular_points, radial_points=2*operator.radial_points)
        refined = SurveyObservation(full_design, refined_specification)
        refined_design = json.loads(json.dumps(full_design))
        refined_design['ns'] = 2*refined_design['ns']-1
        refined_direct = DirectGSM(refined_design)
        refined_operator = SurveyObservation(refined_design, operator_specification)
        operator_checks = {'ap_scales_at_validation_point': list(operator.ap_scales(reference)),
            'ap_only_omitted_delta_chi2': difference_chi2(operator.apply(raw_mean, reference, ap=False), mean),
            'window_only_omitted_delta_chi2': difference_chi2(operator.apply(raw_mean, reference, window=False), mean),
            'both_corrections_omitted_delta_chi2': difference_chi2(correction_stages['Uncorrected, binned'], mean),
            'quadrature_refinement_delta_chi2': difference_chi2(refined.apply(raw_mean, reference), mean),
            'raw_grid_refinement_delta_chi2': difference_chi2(refined_operator.apply(refined_direct.predict(reference), reference), mean),
            'matrix_agreement_max_absolute': float(np.max(np.abs(operator.matrix(reference) @ raw_mean-mean)))}
        if not measured: operator_checks['ap_scales_at_truth'] = operator_checks['ap_scales_at_validation_point']
        np.savez_compressed(output/'observation_stages.npz', s=data_s, ells=data_ells,
            uncorrected=correction_stages['Uncorrected, binned'], ap_only=correction_stages['AP only'], full=mean)
        operator_validation_seconds = time.perf_counter()-started
    if measured:
        limits = config.get('validation', {})
        validation = {'emulator_accuracy': accuracy, 'operator_checks': operator_checks,
            'maximum_emulator_delta_chi2': limits.get('maximum_emulator_delta_chi2', .1),
            'maximum_operator_delta_chi2': limits.get('maximum_operator_delta_chi2', .01)}
        (output/'pre_sampling_validation.json').write_text(json.dumps(validation, indent=2, allow_nan=False))
        if (accuracy['heldout_max_delta_chi2'] > validation['maximum_emulator_delta_chi2'] or
            any(operator_checks[k] > validation['maximum_operator_delta_chi2'] for k in
                ('quadrature_refinement_delta_chi2', 'raw_grid_refinement_delta_chi2'))):
            raise ValueError('Survey validation failed before sampling; inspect pre_sampling_validation.json and improve training/grid/quadrature')
    # Calibration is shared by both samplers; it does not evaluate the direct
    # likelihood or use the injected parameter values.
    started = time.perf_counter()
    proposal = np.asarray(options['proposal']) if 'proposal' in options else proposal_covariance(emu_model, covariance, priors)
    calibration = options.get('calibration')
    calibration_description = None
    if calibration:
        if not emulate_observed or operator is None:
            raise ValueError('Surrogate-only proposal calibration requires observed-vector emulation')
        if calibration['steps']-calibration['burn'] < 8 or calibration['burn'] < 0:
            raise ValueError('Proposal calibration needs at least eight draws after burn-in')
        # This unvalidated global surrogate is used only to choose a fixed
        # proposal. Its draws never enter the reported posterior, and exact
        # fallback remains enabled in the subsequent inference chains.
        proposal_likelihood = CoordinateLikelihood(ObservedLikelihood(emulator, data, covariance,
                                                     likelihood_specification, priors), coordinates)
        pilot_draws = []
        for i, initial_point in enumerate(coordinates.encode(options['initial'])):
            pilot_draws.append(metropolis(proposal_likelihood, initial_point[None,:], proposal,
                steps=calibration['steps'], seed=options['seed']+calibration.get('seed_offset',100000)+i)[0][0])
        pilot_draws = np.asarray(pilot_draws)
        retained = pilot_draws[:,calibration['burn']:].reshape((-1,len(names)))
        calibrated = 2.38**2/len(names)*np.cov(retained,rowvar=False)+1e-6*np.diag(np.diag(proposal))
        proposal = (calibrated+calibrated.T)/2
        np.linalg.cholesky(proposal)
        calibration_description = dict(calibration, scope='Global surrogate only; proposal calibration, not posterior constraints')
        np.savez_compressed(output/'proposal_calibration_chain.npz', chain=pilot_draws,
                            proposal=proposal, metadata=json.dumps(calibration_description))
    calibration_seconds = time.perf_counter()-started
    rng = np.random.default_rng(options['seed'])
    initial = rng.uniform(bounds[:, 0]+.15*np.diff(bounds)[:, 0], bounds[:, 1]-.15*np.diff(bounds)[:, 0],
                          size=(options['chains'], len(names)))
    if 'initial' in options:
        initial = np.asarray(options['initial'], dtype=float)
        if initial.shape != (options['chains'], len(names)) or not all(within_bounds(p, bounds) for p in initial):
            raise ValueError('Supplied initial states must be distinct in-domain chain positions')
    np.savez_compressed(output/'initial_states.npz', initial=initial, proposal=proposal,
                        sampler_transforms=json.dumps(transforms))
    draws, posterior, sampling_time, counters = {}, {}, {}, {}
    for name, likelihood in (('emulator', emu_likelihood), ('direct', direct_likelihood)):
        print(f"Starting {name} MCMC: {options['chains']} chains x {options['steps']} steps, {workers} worker(s)", flush=True)
        before = getattr(likelihood, 'evaluations', 0)
        started = time.perf_counter()
        progress = lambda step, elapsed: print(f"  {name}: {step}/{options['steps']} steps, {elapsed:.1f}s", flush=True)
        worker_arguments = (str(Path(fkpt2.__file__).parent), name, config['design'], str(output/'gsm.fkem'),
                            data, covariance, operator_specification, likelihood_specification, priors,
                            inference_parameters, emulate_observed, config.get('emulator_trust_region'), transforms)
        if schedule == 'independent_chains':
            tasks = [(i, p, proposal, options['steps'], options['seed']+1, name) for i, p in enumerate(coordinates.encode(initial))]
            if workers > 1:
                with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context('spawn'),
                        initializer=initialize_worker, initargs=worker_arguments) as pool:
                    results = list(pool.map(worker_chain, tasks))
            else:
                initialize_worker(*worker_arguments)
                results = list(map(worker_chain, tasks))
            chain, logp = np.array([r[0] for r in results]), np.array([r[1] for r in results])
            # Store physical samples and physical log density, regardless of
            # the internal proposal coordinates.
            if transforms:
                logp -= np.sum(chain[..., [j for j, _ in coordinates.transforms]], axis=-1)
                chain = coordinates.decode(chain)
            acceptance, solver_calls = np.array([r[2] for r in results]), int(sum(r[3] for r in results))
        elif workers > 1:
            with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context('spawn'),
                    initializer=initialize_worker,
                    initargs=worker_arguments) as pool:
                evaluator = ParallelLikelihood(pool, bounds)
                chain, logp, acceptance = metropolis(likelihood, initial, proposal, steps=options['steps'],
                    seed=options['seed']+1, progress=progress, evaluate_batch=evaluator)
            solver_calls = evaluator.solver_evaluations
        else:
            chain, logp, acceptance = metropolis(likelihood, initial, proposal, steps=options['steps'],
                seed=options['seed']+1, progress=progress)
            solver_calls = getattr(likelihood, 'evaluations', 0)-before
        sampling_time[name] = time.perf_counter()-started
        counters[name] = {"likelihood_calls": options['chains']*(options['steps']+1),
                          "direct_solver_evaluations": solver_calls,
                          "CLASS_evaluations": solver_calls if cosmological else 0,
                          "acceptance": acceptance.tolist()}
        np.savez_compressed(output/f'{name}_chain.npz', chain=chain, log_probability=logp,
            acceptance=acceptance, burn=options['burn'], parameter_names=names,
            elapsed_seconds=sampling_time[name], initial=initial, proposal=proposal,
            sampler_transforms=json.dumps(transforms))
        draws[name] = chain
        posterior[name] = summarize(chain, options['burn'], names, truth)
    # Pair benchmark points exactly, cycling the same in-domain points for a
    # longer, more precise measurement of the much faster emulator callable.
    number = config['benchmark']['direct_evaluations']
    points = rng.uniform(bounds[:, 0], bounds[:, 1], (number, len(names)))
    if config['benchmark'].get('point_policy') == 'direct_posterior':
        retained = draws['direct'][:, options['burn']:].reshape((-1, len(names)))
        points = retained[rng.integers(len(retained), size=number)]
    emu_count = config['benchmark']['emulator_evaluations']
    direct_timing, direct_logp = benchmark(direct_likelihood, points)
    emulator_timing, _ = benchmark(emu_likelihood, points[np.arange(emu_count) % number])
    np.savez_compressed(output/'likelihood_comparison.npz', theta=points, direct_logp=direct_logp,
                        emulator_logp=np.array([emu_likelihood(p) for p in points]))
    preparation = generation_seconds+training_seconds+load_seconds+calibration_seconds+operator_setup_seconds+operator_validation_seconds+config.get('pilot_seconds',0)
    saving = direct_timing['median_seconds']-emulator_timing['median_seconds']
    comparison = {}
    for n in names:
        a, b = posterior['direct'][n], posterior['emulator'][n]
        comparison[n] = {"median_shift_in_direct_sigma": (b['median']-a['median'])/a['std'],
                         "interval_width_ratio": (b['q84']-b['q16'])/(a['q84']-a['q16']),
                         "mean_difference": b['mean']-a['mean'],
                         "combined_mean_mcse": float(np.hypot(a['mean_mcse'], b['mean_mcse']))
                             if a['mean_mcse'] is not None and b['mean_mcse'] is not None else None}
    report = {"configuration": config, "parameter_names": names, "truth": truth.tolist() if truth is not None else None,
        "survey_data": survey.describe() if measured else None,
        "validation_theta": reference.tolist(),
        "emulation": {'observed_frame': emulate_observed, 'training_bounds': emulator.bounds.tolist(),
                      'inference_bounds': bounds.tolist(), 'direct_fallback': inference_parameters is not None,
                      'trust_region': config.get('emulator_trust_region')},
        "observation_operator": operator.describe() if operator is not None else None,
        "operator_checks": operator_checks,
        "posterior": posterior, "comparison": comparison, "emulator_accuracy": accuracy,
        "sampler": {"method": "independent random-walk Metropolis", "shared_proposal": proposal.tolist(),
                    "schedule": schedule,
                    "transforms": transforms, "proposal_coordinates": 'transformed' if transforms else 'physical',
                    "proposal_calibration": calibration_description,
                    "workers_per_method": workers, "worker_startup_in_sampling_time": True,
                    "shared_initial_states": initial.tolist(), "evaluations": counters,
                    "diagnostics": "classical unranked split R-hat; initial-monotone-sequence ESS"},
        "runtime": {"generation_seconds": generation_seconds, "training_seconds": training_seconds,
            "pilot_seconds": config.get('pilot_seconds',0),
            "operator_setup_seconds": operator_setup_seconds, "operator_validation_seconds": operator_validation_seconds,
            "training_targets_reused": reused_targets,
            "preparation_scope": "Current run; previously generated training targets are not charged again",
            "model_load_seconds": load_seconds, "proposal_calibration_seconds": calibration_seconds,
            "preparation_seconds": preparation, "direct_mcmc_seconds": sampling_time['direct'],
            "emulator_mcmc_seconds": sampling_time['emulator'], "direct_likelihood": direct_timing,
            "emulator_likelihood": emulator_timing,
            "likelihood_speedup": direct_timing['median_seconds']/emulator_timing['median_seconds'],
            "mcmc_speedup": sampling_time['direct']/sampling_time['emulator'],
            "one_fit_speedup_including_preparation": sampling_time['direct']/(preparation+sampling_time['emulator']),
            "preparation_break_even_likelihood_evaluations": int(np.ceil(preparation/saving)) if saving > 0 else None,
            "break_even_mcmc_fits_at_this_parallelism": preparation/(sampling_time['direct']-sampling_time['emulator'])
                if sampling_time['direct'] > sampling_time['emulator'] else None,
            "likelihood_benchmark_execution": "serial; includes CLASS spectrum generation for CLASS designs"},
        "provenance": {"python": sys.version, "platform": platform.platform(), "numpy": np.__version__,
            "matplotlib": matplotlib.__version__, "solver_binary": fkpt2.__file__,
            "solver_sha256": hashlib.sha256(Path(fkpt2.__file__).read_bytes()).hexdigest(),
            "example_sha256": hashlib.sha256(EXAMPLE_SOURCE.encode()).hexdigest(),
            "observation_code_sha256": hashlib.sha256((PROJECT/'python/fkpt2_observation.py').read_bytes()).hexdigest()
                if operator is not None else None,
            "emulator_workflow_sha256": hashlib.sha256((PROJECT/'python/fkpt2_emulator.py').read_bytes()).hexdigest(),
            "survey_data_code_sha256": hashlib.sha256((PROJECT/'python/fkpt2_survey_data.py').read_bytes()).hexdigest() if measured else None,
            "CLASS_backend": ('native' if 'class' in fkpt2.available_addons() else 'classy') if cosmological else None,
            "OMP_NUM_THREADS": os.environ.get('OMP_NUM_THREADS'), "OPENBLAS_NUM_THREADS": os.environ.get('OPENBLAS_NUM_THREADS')},
        "scope": ("CLASS cosmology + bias/EFT" if cosmological else "Fixed-cosmology bias/EFT")+
                 (" with AP, bin averaging and a synthetic Gaussian survey selection; not an observational analysis"
                  if operator is not None and operator.window_kind == 'gaussian_selection' else
                  " with AP/binning and the specified survey operator; validate estimator conventions for observations"
                  if operator is not None else
                  " software example with coarse quadratures; synthetic model coordinates, no AP/window operator; not an observational analysis")}
    if measured:
        report['scope'] = f"Measured {survey.metadata['label']}; CLASS + GSM and C emulator, identical data/covariance/AP/estimator and priors. " + config.get('analysis_scope', '')
    report['checks'] = {
        'heldout_max_delta_chi2_below_0_1': accuracy['heldout_max_delta_chi2'] < .1,
        'all_split_rhat_below_1_05': all(v['split_rhat'] is not None and v['split_rhat'] < 1.05 for p in posterior.values() for v in p.values()),
        'all_ess_above_100': all(v['ess'] > 100 for p in posterior.values() for v in p.values()),
        'all_median_shifts_below_0_1_sigma': all(abs(v['median_shift_in_direct_sigma']) < .1 for v in comparison.values())}
    if operator is not None:
        report['checks'].update(operator_quadrature_delta_chi2_below_0_01=operator_checks['quadrature_refinement_delta_chi2'] < .01,
            operator_grid_delta_chi2_below_0_01=operator_checks['raw_grid_refinement_delta_chi2'] < .01)
    predictions = {"Direct GSM": direct_model.predict([posterior['direct'][n]['median'] for n in names]),
                   "C emulator": emu_model.predict([posterior['emulator'][n]['median'] for n in names])}
    np.savez_compressed(output/'posterior_predictions.npz', s=data_s, ells=data_ells,
                        direct=predictions['Direct GSM'], emulator=predictions['C emulator'])
    plots(output, draws['direct'], draws['emulator'], report,
          dict(s=data_s, ells=data_ells, data=data, mean=mean, covariance=covariance, stages=correction_stages)
              if correction_stages is not None else dict(s=data_s, ells=data_ells, data=data, mean=mean, covariance=covariance), predictions)
    report['runtime']['complete_example_seconds'] = time.perf_counter()-start_all
    (output/'summary.json').write_text(json.dumps(report, indent=2, allow_nan=False))
    (output/'run_source.py').write_text(EXAMPLE_SOURCE)
    with (output/'parameter_comparison.csv').open('w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['parameter', 'truth', 'method', 'median', 'q16', 'q84', 'split_rhat', 'ess', 'mean_mcse'])
        for n in names:
            for method in ('direct', 'emulator'):
                v = posterior[method][n]
                writer.writerow([n, v['truth'], method, *[v[k] for k in ('median','q16','q84','split_rhat','ess','mean_mcse')]])
    lines = ['GSM emulator / direct MCMC comparison', '', 'Parameter      truth       direct median [16%,84%]       emulator median [16%,84%]']
    for j, n in enumerate(names):
        a, b = posterior['direct'][n], posterior['emulator'][n]
        injected = f'{truth[j]:.6g}' if truth is not None else 'unknown'
        lines.append(f"{n:16s} {injected}   {a['median']:.6g} [{a['q16']:.6g}, {a['q84']:.6g}]   {b['median']:.6g} [{b['q16']:.6g}, {b['q84']:.6g}]")
    lines += ['', f"Direct MCMC: {sampling_time['direct']:.3f} s; emulator MCMC: {sampling_time['emulator']:.3f} s",
              f"Preparation (training, calibration and operator checks): {preparation:.3f} s",
              f"Likelihood speedup: {report['runtime']['likelihood_speedup']:.1f}x",
              f"One-fit speedup including preparation: {report['runtime']['one_fit_speedup_including_preparation']:.2f}x",
              f"Held-out maximum delta chi2: {accuracy['heldout_max_delta_chi2']:.5g}", '', 'Diagnostics/checks:']
    lines += [f"  {name}: {value}" for name, value in report['checks'].items()]
    lines += ['', report['scope'], f'Results: {output}']
    text = '\n'.join(lines)+'\n'
    (output/'summary.txt').write_text(text)
    print(text, flush=True)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--config', type=Path, help='JSON configuration (otherwise selected by --survey or --cosmology)')
    parser.add_argument('--cosmology', action='store_true', help='fit CLASS h and omega_cdm alongside bias and EFT parameters')
    parser.add_argument('--survey', action='store_true', help='fit cosmology with AP, radial bins and a synthetic survey selection')
    parser.add_argument('--check-inputs', action='store_true', help='validate measured data, covariance and operator without training or sampling')
    parser.add_argument('--output', type=Path, help='output directory; defaults to a separate directory for each spectrum policy')
    parser.add_argument('--module-dir', type=Path, help='prefer a Python extension in this directory, e.g. a native CLASS build')
    parser.add_argument('--workers', type=int, help='parallel worker count for both MCMC methods')
    parser.add_argument('--quick', action='store_true', help='96 training points; 200 steps/chain with 50 discarded (check diagnostics)')
    parser.add_argument('--steps', type=int, help='override steps per chain')
    parser.add_argument('--burn', type=int, help='override discarded steps per chain')
    parser.add_argument('--add-noise', action='store_true', help='draw one seeded correlated Gaussian noise realization')
    args = parser.parse_args()
    config_path = args.config or Path(__file__).with_name('survey.json' if args.survey else 'cosmology.json' if args.cosmology else 'config.json')
    config = json.loads(config_path.read_text())
    if args.module_dir:
        sys.path.insert(0, str(args.module_dir.resolve()))
    if 'spectrum' in config['design']:
        config['design']['spectrum'] = str((config_path.resolve().parent/config['design']['spectrum']).resolve())
    if 'survey_data' in config:
        config['survey_data']['path'] = str((config_path.resolve().parent/config['survey_data']['path']).resolve())
    window = config.get('observation_operator', {}).get('window', {})
    if 'path' in window:
        window['path'] = str((config_path.resolve().parent/window['path']).resolve())
    if args.check_inputs:
        if 'survey_data' not in config: parser.error('--check-inputs requires a survey_data configuration')
        from fkpt2_survey_data import SurveyData, gaussian_log_prior
        from fkpt2_observation import SurveyObservation
        survey = SurveyData(config['survey_data'])
        operator = SurveyObservation(config['design'], config['observation_operator'])
        survey.validate_operator(operator)
        bounds = np.asarray(list(config['design']['parameters'].values()), dtype=float)
        gaussian_log_prior(bounds.mean(axis=1), list(config['design']['parameters']), config.get('priors', {}))
        print(json.dumps({'survey_data': survey.describe(), 'operator': operator.describe()}, indent=2))
        return
    if args.quick:
        config['training'].update(samples=96, epochs=600, patience=80)
        config['mcmc'].update(steps=200, burn=50)
    for key in ('steps', 'burn', 'workers'):
        if getattr(args, key) is not None:
            config['mcmc'][key] = getattr(args, key)
    if args.add_noise:
        if 'survey_data' in config: parser.error('--add-noise is only valid for synthetic mocks')
        config['observation']['add_noise'] = True
    output = args.output or PROJECT/('work/gsm_emulator_mcmc_data' if 'survey_data' in config else
                                    'work/gsm_emulator_mcmc_survey' if 'observation_operator' in config else
                                    'work/gsm_emulator_mcmc_cosmology' if 'class' in config['design'] else 'work/gsm_emulator_mcmc')
    run(config, output.resolve())


if __name__ == '__main__':
    main()

#!/usr/bin/env python3
"""Independent CMASS / DESI DR1 RSD studies with both Symmetron models."""
import argparse
import copy
import importlib.util
import json
import os
from pathlib import Path
import sys
import tempfile

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT/'python'))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from fkpt2_inference import atomic_json, load_config
from prepare_desi import RELEASE, download, filename, prepare

SURVEYS = ('cmass', *RELEASE['samples'])
MODELS = {'fast': 'Symmetron', 'full': 'SymmetronFull'}


def profile(survey, model, redshift, fixed_cosmology=False):
    """Explicit exploratory priors; both gravity models share the same domain."""
    template = load_config(ROOT/'hpc/perlmutter/examples/symmetron.json')
    config = copy.deepcopy(template)
    config['class'] = {'n_s': .9649, 'N_ur': 3.046, 'N_ncdm': 0, 'P_k_max_h/Mpc': 20}
    cosmic = {
        'hubble': dict(target='class.h', min=.58, max=.78, ref=.676, proposal=.003),
        'omega_b': dict(target='class.omega_b', min=.020, max=.025, ref=.02237, proposal=.0001),
        'omega_cdm': dict(target='class.omega_cdm', min=.09, max=.15, ref=.12, proposal=.002),
        'As': dict(target='class.A_s', min=1.2e-9, max=3.2e-9, ref=2.1e-9, proposal=3e-11)
    }
    if fixed_cosmology:
        config['class'].update({p['target'][6:]: p['ref'] for p in cosmic.values()})
        cosmic = {}
    parameters = {
        'beta0': dict(target='symmetron.beta0', min=0., max=1.2, ref=.5, proposal=.03),
        'm0': dict(target='symmetron.m0', min=.05, max=1., ref=.15, proposal=.015),
        'a_ssb': dict(target='symmetron.a_ssb', min=.25, max=.75, ref=.5, proposal=.01),
        'bias1': dict(target='b1', min=.5, max=3.5, ref=2., proposal=.03),
        'bias2': dict(target='b2', min=-5., max=5., ref=.1, proposal=.1),
        'eft0': dict(target='alpha0', min=-100., max=100., ref=0., proposal=2.),
        'eft2': dict(target='alpha2', min=-150., max=150., ref=0., proposal=3.),
        'shot': dict(target='pshotp', min=-10000., max=10000., ref=0., proposal=100.)
    }
    config['parameters'] = {**cosmic, **parameters}
    config['solver'].update(model=MODELS[model], zout=redshift, screening=1,
                            tauini=-4., is_PS_input_LCDM=1)
    config['model_options'] = {'beta0': .5, 'm0': .15, 'a_ssb': .5}
    config['training'].update(samples=8192, layers=[192, 192, 192], seed=314159)
    config['validation']['samples'] = 128
    config['likelihood'] = {'kind': 'hartlap' if survey == 'cmass' else 'gaussian'}
    config['description'] = f'{survey}: independent {MODELS[model]} RSD monopole/quadrupole inference'
    config['scope'] = (
        'Exploratory flat LCDM, massless-neutrino Symmetron power-spectrum fit. '
        'All fitted coordinates have uniform priors in their stated linear units. '
        'GR CLASS seed at the sample redshift is growth-rescaled once; common primordial amplitude. '
        'Local-Lagrangian bs2/b3nl, fixed alpha4=ctilde=0, signed constant residual shot noise. '
        'Fast omits nonlinear scalar vertices; Full includes them through one loop under '
        'quasi-static tracking-minimum and weak-coupling assumptions. '
        'Independent survey/tracer fits; no compressed BAO and no DESI-CMASS combination. '
        'Released DESI covariance calibrations are retained, including its reference parameter-count assumption; '
        'this fkPT2 model and nuisance priors do not reproduce the DESI baseline theory analysis.'
    )
    return config


def import_workflow():
    spec = importlib.util.spec_from_file_location('symmetron_hpc_workflow', ROOT/'hpc/perlmutter/workflow.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def prepare_studies(args, models):
    for survey in args.survey:
        data = args.work/'data'/f'{survey}_pk.npz'
        if survey == 'cmass':
            spec = importlib.util.spec_from_file_location('symmetron_cmass_data', ROOT/'hpc/perlmutter/prepare_data.py')
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            source = args.source_dir/'boss_dr12_2pt.h5'
            if args.download:
                module.download(source)
            # Preserve prepared bytes used by any existing validation or chains.
            if data.exists():
                with tempfile.TemporaryDirectory(dir=data.parent) as directory:
                    expected = Path(directory)/'cmass.npz'
                    metadata = module.prepare_power(source, expected, maximum=args.kmax)
                    with np.load(data, allow_pickle=False) as bundle, np.load(expected, allow_pickle=False) as original:
                        if (set(bundle.files) != set(original.files) or
                                any(not np.array_equal(bundle[key], original[key]) for key in original.files)):
                            raise ValueError('Existing CMASS preparation differs; use a new --work directory')
            else:
                metadata = module.prepare_power(source, data, maximum=args.kmax)
        else:
            source = args.source_dir/filename(survey)
            if args.download:
                download(source, survey)
            metadata = prepare(source, data, survey, maximum=args.kmax)
        for model in models:
            config = profile(survey, model, metadata['redshift'], args.fixed_cosmology)
            path = args.work/'configs'/f'{survey}_{model}.json'
            if path.exists() and json.loads(path.read_text()) != config:
                raise ValueError(f'Configuration exists with changes: {path}; keep it or choose a new --work directory')
            atomic_json(path, config)
            load_config(path)
            print(f'Prepared {survey}/{model}: {path}', flush=True)


def posterior_check(config_path, data, output, *, samples, workers, backend):
    """Check weighted post-burn chain draws against fresh native calculations."""
    from fkpt2_inference import (InferenceModel, identity, predictions, sha256)
    verify_chain_target(config_path, data, output, backend)
    chain = load_chain(output, backend)
    config = load_config(config_path)
    model = InferenceModel(config_path, data, output)
    if samples < 1:
        raise ValueError('Need at least one posterior validation point')
    indices = np.random.default_rng(721904).choice(len(chain.samples), size=samples,
                                                p=chain.weights/chain.weights.sum())
    columns = [chain.index[name] for name in config['parameters']]
    points = chain.samples[indices][:, columns]
    truth = np.array(list(predictions(config, data, points, workers)))
    predicted = model.model.predict(points)
    residual = (predicted-truth) @ model.measurement.whitener.T
    chi2 = model.measurement.policy['precision_scale']*np.sum(residual**2, axis=1)
    delta = np.array([model.measurement.logp(p)-model.measurement.logp(t) for p, t in zip(predicted, truth)])
    passed = bool(chi2.max() <= config['validation']['max_emulator_chi2'] and
                  np.max(np.abs(delta)) <= config['validation']['max_abs_delta_loglike'])
    report = dict(passed=passed, identity=identity(config, data), model_sha256=sha256(output/'model.fkem'),
                  samples=samples, chain_backend=backend, max_emulator_chi2=float(chi2.max()),
                  max_abs_delta_loglike=float(np.max(np.abs(delta))),
                  scope='Weighted posterior native cross-check; does not establish chain convergence or theory accuracy')
    np.savez_compressed(output/f'posterior-check-{backend}.npz', X=points, truth=truth, prediction=predicted,
                        error_chi2=chi2, delta_loglike=delta)
    atomic_json(output/f'posterior-check-{backend}.json', report)
    print(json.dumps(report, indent=2))
    if not passed:
        raise SystemExit('Posterior emulator accuracy check failed; retrain and rerun chains in a new study')


def load_chain(output, backend):
    import getdist
    getdist.cache_dir = str(output/'getdist-cache')
    Path(getdist.cache_dir).mkdir(parents=True, exist_ok=True)
    return getdist.loadMCSamples(str(output/f'chains/{backend}'), no_cache=True, settings={'ignore_rows': .3})


def verify_chain_target(config_path, data, output, backend):
    from fkpt2_inference import identity, sha256
    saved = json.loads((output/f'run-{backend}.json').read_text())
    expected = dict(target_identity=identity(load_config(config_path), data), backend=backend,
                    model_sha256=sha256(output/'model.fkem') if backend == 'emulator' else None)
    if any(saved.get(key) != value for key, value in expected.items()):
        raise ValueError('Saved chain target differs from current data, model or implementation')


def plot_analysis(config_path, data, output, backend):
    os.environ.setdefault('MPLBACKEND', 'Agg')
    cache = output/'matplotlib-cache'
    cache.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault('MPLCONFIGDIR', str(cache))
    import matplotlib.pyplot as plt
    from getdist import plots
    from fkpt2_inference import InferenceModel
    chain = load_chain(output, backend)
    config = load_config(config_path)
    names = list(config['parameters'])
    plotter = plots.get_subplot_plotter()
    plotter.triangle_plot([chain], params=names, filled=True)
    plotter.export(str(output/f'triangle-{backend}.png'))
    plt.close(plotter.fig)
    native = InferenceModel(config_path, data, output, backend=backend)
    best = chain.samples[np.argmin(chain.loglikes), [chain.index[name] for name in names]]
    prediction = native.model.predict(best).reshape(2, -1)
    measured = native.measurement
    observed = measured.data.reshape(2, -1)
    error = np.sqrt(np.diag(measured.covariance)).reshape(2, -1)
    fig, axes = plt.subplots(2, 2, figsize=(10, 6), sharex=True)
    for i, ell in enumerate((0, 2)):
        axes[0, i].errorbar(measured.x, observed[i]*measured.x, yerr=error[i]*measured.x,
                            fmt='.', label='Measured')
        axes[0, i].plot(measured.x, prediction[i]*measured.x, label=MODELS['full' if config['solver']['model'] == 'SymmetronFull' else 'fast'])
        axes[0, i].set_ylabel(f'k P{ell}(k) [(Mpc/h fid)$^2$]')
        axes[0, i].legend()
        axes[1, i].axhline(0, color='k', linewidth=.7)
        axes[1, i].plot(measured.x, (observed[i]-prediction[i])/error[i], '.')
        axes[1, i].set(xlabel='k [h fid/Mpc]', ylabel='Residual / diagonal sigma')
    fig.suptitle(measured.metadata['label']+'; best saved posterior sample')
    fig.tight_layout()
    fig.savefig(output/f'multipoles-{backend}.png', dpi=160)
    plt.close(fig)
    atomic_json(output/f'best-sample-{backend}.json', dict(parameters=dict(zip(names, best.tolist())),
                log_likelihood=measured.logp(prediction.ravel()),
                scope='Best retained chain sample, not an independent optimization; inspect convergence'))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=['prepare', 'generate', 'train', 'validate', 'yaml', 'sample', 'analyze', 'posterior-check'])
    parser.add_argument('--model', choices=['fast', 'full', 'both'], default='both')
    parser.add_argument('--survey', nargs='+', choices=SURVEYS, default=['cmass', 'desi-lrg1'])
    parser.add_argument('--work', type=Path, default=ROOT/'work/symmetron_mcmc')
    parser.add_argument('--source-dir', type=Path, help='Original public HDF5 files, default WORK/raw')
    parser.add_argument('--download', action='store_true', help='prepare only: fetch checksum-pinned original releases')
    parser.add_argument('--fixed-cosmology', action='store_true', help='prepare only: fit gravity and nuisance at fixed background')
    parser.add_argument('--kmax', type=float, default=.17, help='prepare only: observed k maximum, .02 < kmax <= .2')
    parser.add_argument('--workers', type=int, default=1)
    parser.add_argument('--samples', type=int, help='Override generation, validation or posterior-check point count')
    parser.add_argument('--backend', choices=['emulator', 'direct'], default='emulator')
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--max-samples', type=int)
    parser.add_argument('--expect-mpi', type=int)
    args = parser.parse_args(argv)
    args.work = args.work.resolve()
    args.source_dir = (args.source_dir or args.work/'raw').resolve()
    models = list(MODELS) if args.model == 'both' else [args.model]
    if len(set(args.survey)) != len(args.survey):
        parser.error('List each survey once')
    if args.workers < 1 or args.samples is not None and args.samples < 1:
        parser.error('Workers and sample counts must be positive')
    if not .02 < args.kmax <= .2:
        parser.error('Use .02 < kmax <= .2')
    if args.stage != 'prepare' and (args.download or args.fixed_cosmology or args.kmax != .17 or '--source-dir' in (argv or sys.argv[1:])):
        parser.error('Data preparation options belong to the prepare stage; later stages read saved configurations')
    if args.stage == 'sample' and (len(models) != 1 or len(args.survey) != 1):
        parser.error('Sample one independent model/survey per MPI job: choose --model fast|full and one --survey')
    if args.stage == 'prepare':
        prepare_studies(args, models)
        return
    workflow = import_workflow()
    for survey in args.survey:
        for model in models:
            config = args.work/'configs'/f'{survey}_{model}.json'
            data = args.work/'data'/f'{survey}_pk.npz'
            output = args.work/survey/model
            if args.stage == 'analyze':
                verify_chain_target(config, data, output, args.backend)
            if args.stage == 'posterior-check':
                posterior_check(config, data, output, samples=args.samples or 64,
                                workers=args.workers, backend=args.backend)
                continue
            forwarded = [args.stage, 'symmetron' if model == 'fast' else 'symmetron_full',
                         '--config', str(config), '--data', str(data), '--work', str(args.work),
                         '--name', f'{survey}/{model}', '--workers', str(args.workers), '--backend', args.backend]
            for name in ('samples', 'max_samples', 'expect_mpi'):
                value = getattr(args, name)
                if value is not None:
                    forwarded.extend(['--'+name.replace('_', '-'), str(value)])
            if args.resume:
                forwarded.append('--resume')
            workflow.main(forwarded)
            if args.stage == 'analyze':
                plot_analysis(config, data, output, args.backend)


if __name__ == '__main__':
    main()

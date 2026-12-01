#!/usr/bin/env python3
"""Compare production posteriors and diagnose weighted Cobaya chain histories."""
import argparse
import csv
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT/'python'))
from fkpt2_inference import InferenceModel, atomic_json, identity, load_config, sha256


def weighted_quantile(values, weights, probabilities):
    order = np.argsort(values)
    values, weights = np.asarray(values)[order], np.asarray(weights)[order]
    integer = np.rint(weights).astype(np.int64)
    if np.any(integer <= 0) or not np.allclose(integer, weights, rtol=0, atol=1e-8):
        raise ValueError('Quantiles require raw integer Metropolis multiplicities')
    cumulative = np.cumsum(integer)
    ranks = np.asarray(probabilities)*(cumulative[-1]-1)
    lower, upper = np.floor(ranks).astype(np.int64), np.ceil(ranks).astype(np.int64)
    low = values[np.searchsorted(cumulative, lower, side='right')]
    high = values[np.searchsorted(cumulative, upper, side='right')]
    return low+(ranks-lower)*(high-low)


def compress_balanced_chains(chains):
    """Retain exactly the diagnostic population with compact rejection weights."""
    values, weights = [], []
    for chain in chains:
        changed = np.any(chain[1:] != chain[:-1], axis=1)
        first = np.r_[0, np.flatnonzero(changed)+1]
        values.append(chain[first])
        weights.append(np.diff(np.r_[first, len(chain)]))
    return np.concatenate(values), np.concatenate(weights)


def expand_tail(values, weights, draws):
    """Recover rejected states without allocating discarded early iterations."""
    weights = np.asarray(weights)
    rounded = np.rint(weights).astype(np.int64)
    if np.any(rounded <= 0) or not np.allclose(weights, rounded, rtol=0, atol=1e-8):
        raise ValueError('Diagnostics require positive integer Metropolis multiplicities, without importance weights')
    total = int(rounded.sum())
    if not 1 <= draws <= total:
        raise ValueError('Requested tail exceeds the recorded chain history')
    discard = total-draws
    cumulative = np.cumsum(rounded)
    first = int(np.searchsorted(cumulative, discard, side='right'))
    tail_weights = rounded[first:].copy()
    before = int(cumulative[first-1]) if first else 0
    tail_weights[0] -= discard-before
    return np.repeat(values[first:], tail_weights, axis=0)


def read_chains(prefix, names, burn=.3, max_draws=1000000):
    """Discard burn-in rows, then restore exact chronological repeated states."""
    if not 0 <= burn < 1:
        raise ValueError('Burn fraction must be in [0,1)')
    prefix = Path(prefix)
    paths = sorted((p for p in prefix.parent.glob(prefix.name+'.*.txt')
                    if p.stem.rsplit('.', 1)[-1].isdigit()),
                   key=lambda p: int(p.stem.rsplit('.', 1)[-1]))
    if len(paths) < 2:
        raise ValueError('At least two independent chains are needed; production requires four')
    values, weights, histories = [], [], []
    for path in paths:
        with path.open() as stream:
            header = stream.readline().lstrip('#').split()
        indices = [header.index(name) for name in names]
        weight_index = header.index('weight')
        table = np.atleast_2d(np.loadtxt(path))
        retained = table[int(len(table)*burn):]
        if retained.shape[0] < 8 or not np.isfinite(retained).all():
            raise ValueError('Each retained chain needs at least eight finite rows')
        x, w = retained[:, indices], retained[:, weight_index]
        rounded = np.rint(w)
        if np.any(rounded <= 0) or not np.allclose(w, rounded, rtol=0, atol=1e-8):
            raise ValueError('Raw integer Metropolis chain weights are required')
        values.append(x)
        weights.append(w)
        histories.append(dict(path=str(path.resolve()), sha256=sha256(path),
                              rows=len(table), retained_rows=len(retained),
                              retained_iterations=int(rounded.sum())))
    count = min(max_draws, *(h['retained_iterations'] for h in histories))
    if count < 16:
        raise ValueError('Not enough retained iterations for split-chain diagnostics')
    chains = np.array([expand_tail(x, w, count) for x, w in zip(values, weights)])
    return chains, np.concatenate(values), np.concatenate(weights), histories


def diagnose(chains, names, *, rhat_limit=1.01, minimum_ess=1000):
    import arviz as az
    def finite(value):
        scalar = float(np.asarray(value))
        return scalar if np.isfinite(scalar) else None
    result = {}
    for i, name in enumerate(names):
        x = chains[:, :, i]
        result[name] = dict(rank_rhat=finite(az.rhat(x, method='rank')),
                            bulk_ess=finite(az.ess(x, method='bulk')),
                            tail_ess=finite(az.ess(x, method='tail', prob=(.05, .95))),
                            mean_mcse=finite(az.mcse(x, method='mean')),
                            median_mcse=finite(az.mcse(x, method='median')),
                            q16_mcse=finite(az.mcse(x, method='quantile', prob=.16)),
                            q84_mcse=finite(az.mcse(x, method='quantile', prob=.84)))
    valid = all(all(v[k] is not None for k in ('rank_rhat', 'bulk_ess', 'tail_ess')) for v in result.values())
    passed = bool(chains.shape[0] >= 4 and valid and all(
        v['rank_rhat'] < rhat_limit and min(v['bulk_ess'], v['tail_ess']) >= minimum_ess
        for v in result.values()))
    return dict(arviz_version=az.__version__, tail_probabilities=[.05, .95], chains=chains.shape[0],
                retained_iterations_per_chain=chains.shape[1], parameters=result,
                maximum_rank_rhat=max((v['rank_rhat'] for v in result.values() if v['rank_rhat'] is not None), default=None),
                minimum_bulk_ess=min((v['bulk_ess'] for v in result.values() if v['bulk_ess'] is not None), default=None),
                minimum_tail_ess=min((v['tail_ess'] for v in result.values() if v['tail_ess'] is not None), default=None),
                diagnostics_passed=passed, criteria=dict(chains=4, rank_rhat_less_than=rhat_limit,
                                                       bulk_and_tail_ess_at_least=minimum_ess),
                definition='ArviZ rank-normalized split R-hat including folded check; bulk ESS and minimum quantile ESS at the 5th/95th percentiles. Integer rejection multiplicities restored. Equal-length chronological tails after row-based burn-in.',
                sources=['https://python.arviz.org/en/v0.22.0/api/generated/arviz.rhat.html',
                         'https://python.arviz.org/en/v0.22.0/api/generated/arviz.ess.html'])


def runtime_for(work, model):
    controllers = work/'controllers.json'
    specification = json.loads(controllers.read_text()).get(model, {}) if controllers.exists() else {}
    runtime = Path(specification.get('runtime', work/'runtime'))
    return runtime if (runtime/'sitecustomize.py').exists() else None


def analysis_work(work,model):
    path=work/'controllers.json'
    if path.exists():
        specification=json.loads(path.read_text()).get(model,{})
        if specification.get('analysis_work'):
            return Path(specification['analysis_work']).resolve()
    return work


def provenance(work, survey, model):
    output = work/survey/model
    paths = [Path(__file__), work/f'configs/{survey}_{model}.json', work/f'data/{survey}_pk.npz',
             output/'model.fkem', output/'validation.json', output/'posterior-check-emulator.json',
             output/'run-emulator.json']
    paths.extend(sorted((output/'chains').glob('emulator.*.txt')))
    paths.extend([Path(__file__).with_name('native_recovery.py'), output/'run-delayed.json',
                  output/'native-audit.json', work/'sampler-runtime/symmetron_native_corrected.py'])
    paths.extend(sorted((output/'chains').glob('delayed.*.txt')))
    paths.extend([output/'model.npz',output/'validation-fresh.json'])
    paths.extend(Path(__file__).with_name(name) for name in
                 ('basis_math.py','basis_native.py','basis_model.py','basis_cobaya.py','basis_sample.py','growth_mean.py'))
    runtime = runtime_for(work, model)
    if runtime is not None:
        paths.extend(p for p in runtime.iterdir() if p.is_file())
    return {str(p.resolve()):sha256(p) if p.exists() else None for p in paths}


def study_report(work, survey, model, burn=.3, make_plots=True):
    from run import verify_chain_target
    work=analysis_work(work,model)
    output = work/survey/model
    config_path = work/f'configs/{survey}_{model}.json'
    data = work/f'data/{survey}_pk.npz'
    config = load_config(config_path)
    basis=(output/'model.npz').exists()
    corrected = (output/'run-delayed.json').exists()
    backend = 'delayed' if corrected else 'emulator'
    if basis:
        if corrected:raise ValueError('Do not mix factorized emulator and native-corrected chains')
        from basis_model import BasisEmulator
        from basis_sample import verify_run
        verify_run(work,survey)
        emulator=BasisEmulator(config_path,data,output)
        model_sha=emulator.model_sha256
    elif corrected:
        from native_recovery import verify_delayed_target
        verified_target = verify_delayed_target(work, survey, model)
    else:
        verify_chain_target(config_path, data, output, 'emulator')
        InferenceModel(config_path, data, output)  # Reject failed/stale emulator-only runs.
    if not basis:model_sha=sha256(output/'model.fkem')
    names = list(config['parameters'])
    chains, values, weights, histories = read_chains(output/f'chains/{backend}', names, burn)
    values, weights = compress_balanced_chains(chains)
    report = diagnose(chains, names)
    report.update(survey=survey, model=model, burn_fraction_of_rows=burn, histories=histories,
                  identity=identity(config, data), model_sha256=model_sha,
                  backend=backend, posterior_target='direct' if corrected else 'emulator',
                  model_engine='factorized-polynomial-rbf' if basis else 'neural-network',
                  chain_prefix=str((output/f'chains/{backend}').resolve()),
                  analysis_directory=str(output.resolve()))
    report['constraints_population'] = 'Same balanced chronological tails as the convergence diagnostics, with rejection multiplicities included'
    report['constraints'] = {}
    for i, name in enumerate(names):
        x = values[:, i]
        lo95, lo68, median, hi68, hi95 = weighted_quantile(x, weights, [.025, .16, .5, .84, .975])
        mean = float(np.average(x, weights=weights))
        prior = [config['parameters'][name]['min'], config['parameters'][name]['max']]
        prior_width = prior[1]-prior[0]
        report['constraints'][name] = dict(mean=mean, std=float(np.sqrt(np.average((x-mean)**2, weights=weights))),
            median=float(median), q025=float(lo95), q16=float(lo68), q84=float(hi68), q975=float(hi95),
            prior=prior, interval95_prior_fraction=float((hi95-lo95)/prior_width),
            broad_within_prior=bool(hi95-lo95 > .85*prior_width),
            near_prior_boundary=bool(min(lo95-prior[0], prior[1]-hi95) < .01*prior_width))
    gate = json.loads((output/'validation.json').read_text())
    check_path = output/('native-audit.json' if corrected else 'posterior-check-emulator.json')
    check = json.loads(check_path.read_text()) if check_path.exists() else {}
    report['emulator_validation_passed'] = gate.get('passed') is True
    report['posterior_native_check_passed'] = bool(check.get('passed') is True
        and check.get('identity') == identity(config, data)
        and check.get('model_sha256') == model_sha)
    if corrected:
        from native_recovery import chain_hashes
        report['posterior_native_check_passed'] &= bool(
            check.get('sampler_sha256') == verified_target['sampler_sha256']
            and check.get('chain_sha256') == chain_hashes(output))
    report['ready_for_interpretation'] = bool(report['diagnostics_passed'] and
        (corrected or report['emulator_validation_passed']) and report['posterior_native_check_passed'])
    if corrected:
        report['sampling_method'] = 'Native-corrected delayed acceptance; fixed surrogate proposes states, native likelihood determines the posterior'
        report['definition'] = report['definition'].replace('Metropolis', 'outer native Metropolis')
        report['screening'] = [json.loads(p.read_text()) for p in sorted(output.glob('delayed-screening.*.json'))]
    report['provenance'] = provenance(work, survey, model)
    atomic_json(output/'convergence.json', report)
    if make_plots:
        os.environ.setdefault('MPLBACKEND', 'Agg')
        import matplotlib.pyplot as plt
        fig, axes = plt.subplots(len(names), 1, figsize=(11, 1.6*len(names)), sharex=True)
        stride = max(1, chains.shape[1]//3000)
        for j, (name, axis) in enumerate(zip(names, np.atleast_1d(axes))):
            for i in range(chains.shape[0]):
                axis.plot(np.arange(0, chains.shape[1], stride), chains[i, ::stride, j],
                          lw=.5, alpha=.7, label=f'Chain {i+1}')
            axis.set_ylabel(name)
        np.atleast_1d(axes)[0].legend(ncol=4, fontsize=8)
        np.atleast_1d(axes)[-1].set_xlabel('Retained Metropolis iteration (rejections included)')
        fig.suptitle(f'{survey} / {model}: chronological chain traces')
        fig.tight_layout()
        fig.savefig(output/'chain-traces.png', dpi=130)
        plt.close(fig)
        fig, axes = plt.subplots(1, 2, figsize=(12, 5))
        y = np.arange(len(names))
        axes[0].plot([report['parameters'][n]['rank_rhat'] for n in names], y, 'o')
        axes[0].axvline(1.01, color='r', ls='--', label='1.01')
        axes[0].set(yticks=y, yticklabels=names, xlabel='Rank-normalized split R-hat')
        axes[0].legend()
        for key, marker in [('bulk_ess', 'o'), ('tail_ess', 's')]:
            axes[1].plot([report['parameters'][n][key] for n in names], y, marker, label=key)
        axes[1].axvline(1000, color='r', ls='--')
        axes[1].set(yticks=y, yticklabels=names, xlabel='Effective sample size', xscale='log')
        axes[1].legend()
        fig.suptitle(f'{survey} / {model}: convergence diagnostics')
        fig.tight_layout()
        fig.savefig(output/'convergence.png', dpi=160)
        plt.close(fig)
    return report


def verified_report(work, survey, model, make_plots):
    """Verify each model in its own frozen runtime; combine only the statistics."""
    work=analysis_work(work,model)
    output = work/survey/model
    path = output/'convergence.json'
    if path.exists():
        cached = json.loads(path.read_text())
        plots_exist = all((output/name).exists() for name in ('convergence.png', 'chain-traces.png'))
        if cached.get('provenance') == provenance(work, survey, model) and (not make_plots or plots_exist):
            return cached
    runtime = runtime_for(work, model)
    if runtime is None:
        return study_report(work, survey, model, make_plots=make_plots)
    env = dict(os.environ, PYTHONPATH=str(runtime), FKPT2_PRODUCTION_RUNTIME=str(runtime))
    command = [sys.executable, str(Path(__file__).resolve()), '--study', '--work', str(work),
               '--survey', survey, '--model', model]
    if not make_plots:
        command.append('--no-plots')
    result = subprocess.run(command, env=env, capture_output=True, text=True)
    if result.returncode:
        detail = result.stderr.strip().splitlines()[-1] if result.stderr.strip() else 'Study report is not ready'
        if 'FileNotFoundError' in detail:
            raise FileNotFoundError(detail)
        raise ValueError(detail)
    return json.loads(path.read_text())


def compare(work, surveys, make_plots=True):
    output = work/'comparison'
    output.mkdir(parents=True, exist_ok=True)
    reports, pending = {}, {}
    for survey in surveys:
        reports[survey] = {}
        for model in ('fast', 'full'):
            try:
                reports[survey][model] = verified_report(work, survey, model, make_plots)
            except FileNotFoundError:
                state_path = work/f'state/{survey}_{model}.json'
                stage = json.loads(state_path.read_text())['stage'] if state_path.exists() else 'queued'
                pending[f'{survey}/{model}'] = f'{stage}; production chain/validation outputs are not ready'
            except (OSError, ValueError, KeyError) as error:
                message = str(error)
                if any(text in message for text in ('At least two independent chains',
                    'Each retained chain needs at least eight finite rows',
                    'Not enough retained iterations for split-chain diagnostics')):
                    state_path = work/f'state/{survey}_{model}.json'
                    stage = json.loads(state_path.read_text())['stage'] if state_path.exists() else 'queued'
                    message = f'{stage}; insufficient post-burn production samples for convergence diagnostics'
                pending[f'{survey}/{model}'] = message
    rows = []
    for survey, models in reports.items():
        for model, report in models.items():
            for name, constraint in report['constraints'].items():
                rows.append(dict(survey=survey, model=model, parameter=name,
                                 **{k:v for k,v in constraint.items() if k != 'prior'},
                                 **report['parameters'][name],
                                 ready_for_interpretation=report['ready_for_interpretation']))
    if rows:
        with (output/'constraints.csv').open('w', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    if make_plots:
        from getdist import MCSamples
        from getdist import plots
        import matplotlib.pyplot as plt
        for survey, models in reports.items():
            if not models:
                continue
            chains = []
            order = [m for m in ('fast', 'full') if m in models]
            labels_for_models = ['Fast Symmetron' if m == 'fast' else 'SymmetronFull' for m in order]
            ready = all(models[m]['ready_for_interpretation'] for m in order)
            for model in order:
                names = list(models[model]['constraints'])
                backend = models[model].get('backend', 'emulator')
                prefix=Path(models[model].get('chain_prefix',work/survey/model/f'chains/{backend}'))
                balanced, _, _, _ = read_chains(prefix, names,
                                               models[model]['burn_fraction_of_rows'])
                values, weights = compress_balanced_chains(balanced)
                sampling=Path(models[model].get('analysis_directory',work/survey/model))/'production-sampling-info.json'
                labels = json.loads(sampling.read_text()).get('parameters', {}) if sampling.exists() else {}
                chains.append(MCSamples(samples=values, weights=weights, names=names,
                    labels=[labels.get(n, {}).get('latex', n) for n in names],
                    ranges={n:models[model]['constraints'][n]['prior'] for n in names}))
            plotter = plots.get_subplot_plotter()
            plotter.triangle_plot(chains, params=['beta0', 'm0', 'a_ssb'], filled=True,
                                  legend_labels=labels_for_models)
            if not ready:
                plotter.fig.suptitle('Preliminary: convergence/native audit incomplete', fontsize=11)
            plotter.export(str(output/f'{survey}-gravity-posteriors.png'))
            plt.close(plotter.fig)
            cosmic = [n for n in ('hubble', 'omega_b', 'omega_cdm', 'As') if n in models[order[0]]['constraints']]
            if cosmic:
                plotter = plots.get_subplot_plotter()
                plotter.triangle_plot(chains, params=cosmic, filled=True,
                                      legend_labels=labels_for_models)
                if not ready:
                    plotter.fig.suptitle('Preliminary: convergence/native audit incomplete', fontsize=11)
                plotter.export(str(output/f'{survey}-cosmology-posteriors.png'))
                plt.close(plotter.fig)
    complete = bool(not pending and all(r['ready_for_interpretation'] for models in reports.values() for r in models.values()))
    summary = dict(complete=complete, surveys=reports, pending=pending,
                   scope='Independent survey/tracer posteriors; model overlays are descriptive, not a Bayes-factor or tension test.')
    atomic_json(output/'summary.json', summary)
    lines = ['Symmetron production posterior comparison', '',
             'Status: '+('all diagnostics and native checks passed' if complete else 'incomplete; inspect pending studies and diagnostic flags'), '']
    for survey, models in reports.items():
        for model, report in models.items():
            lines.append(f"{survey}/{model} ({report.get('backend', 'emulator')}): max rank R-hat={report['maximum_rank_rhat']}; min bulk/tail ESS={report['minimum_bulk_ess']}/{report['minimum_tail_ess']}; ready={report['ready_for_interpretation']}")
            for name in ('beta0', 'm0', 'a_ssb'):
                if name in report['constraints']:
                    c = report['constraints'][name]
                    lines.append(f"  {name}: {c['median']:.7g} [{c['q16']:.7g}, {c['q84']:.7g}] (68%); [{c['q025']:.7g}, {c['q975']:.7g}] (95%)")
    lines.extend(f'{name}: pending: {message}' for name, message in pending.items())
    (output/'report.txt').write_text('\n'.join(lines)+'\n')
    print('\n'.join(lines), flush=True)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--work', type=Path, required=True)
    parser.add_argument('--survey', nargs='+', default=['cmass', 'desi-lrg1'])
    parser.add_argument('--no-plots', action='store_true')
    parser.add_argument('--study', action='store_true', help='Diagnose one study in its selected runtime')
    parser.add_argument('--model', choices=['fast', 'full'])
    args = parser.parse_args()
    os.environ.setdefault('MPLBACKEND', 'Agg')
    cache = args.work.resolve()/'matplotlib-cache'
    cache.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault('MPLCONFIGDIR', str(cache))
    if args.study:
        if len(args.survey) != 1 or args.model is None:
            parser.error('--study needs one --survey and --model')
        study_report(args.work.resolve(), args.survey[0], args.model, make_plots=not args.no_plots)
    else:
        compare(args.work.resolve(), args.survey, not args.no_plots)


if __name__ == '__main__':
    main()

"""Provenance and independent audits for native-corrected production chains."""
import argparse
import importlib
import json
from pathlib import Path
import shutil
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT/'python'))
from fkpt2_inference import (Measurement, atomic_json, identity, load_config,
                             predictions, sha256)


def pinned_sampler(work):
    directory = Path(work)/'sampler-runtime'
    path = directory/'symmetron_native_corrected.py'
    if not path.exists():
        raise ValueError('Freeze the tested native-correction sampler before production')
    manifest = json.loads((directory/'manifest.json').read_text())
    if manifest['sha256'] != sha256(path):
        raise ValueError('Pinned sampler implementation changed')
    sys.path.insert(0, str(directory))
    return importlib.import_module('symmetron_native_corrected')


def freeze_sampler(work):
    directory = Path(work)/'sampler-runtime'
    path = directory/'symmetron_native_corrected.py'
    source = Path(__file__).with_name('delayed_acceptance.py')
    directory.mkdir(parents=True, exist_ok=True)
    if path.exists() and sha256(path) != sha256(source):
        raise ValueError('Existing sampler snapshot differs; use a separate production work directory')
    if not path.exists():
        shutil.copyfile(source, path)
        path.chmod(0o444)
        atomic_json(directory/'manifest.json', dict(sha256=sha256(path), source=str(source),
            algorithm='Fixed reversible surrogate subchain plus native acceptance correction; state-independent native-MH mixture',
            sources=['https://doi.org/10.1198/106186005X76983', 'https://doi.org/10.1137/22M1476770']))
    return path


def checked_gate(config, data, output):
    """Native numerical gate must pass; retain the actual failed NN diagnostics."""
    path = output/'validation.json'
    if not path.exists():
        return False
    gate = json.loads(path.read_text())
    return bool(gate.get('identity') == identity(config, data)
        and gate.get('model_sha256') == sha256(output/'model.fkem')
        and gate.get('limits') == config['validation']
        and gate.get('validation_samples', 0) >= config['validation']['samples']
        and np.isfinite(gate.get('reference_numerical_chi2', np.inf))
        and gate['reference_numerical_chi2'] <= config['validation']['max_numerical_chi2'])


def delayed_target(work, survey, model):
    config = load_config(work/f'configs/{survey}_{model}.json')
    data = work/f'data/{survey}_pk.npz'
    output = work/survey/model
    pinned_sampler(work)
    if not checked_gate(config, data, output):
        raise ValueError('Native numerical validation is missing, failed or stale')
    sampler = work/'sampler-runtime/symmetron_native_corrected.py'
    return dict(target_identity=identity(config, data), backend='delayed',
                posterior_target='direct', model_sha256=sha256(output/'model.fkem'),
                sampler_sha256=sha256(sampler), sampler_path=str(sampler.resolve()))


def record_delayed_run(work, survey, model, resume, options, ranks):
    output = work/survey/model
    manifest = output/'run-delayed.json'
    target = delayed_target(work, survey, model)
    target['kernel'] = {k: options[k] for k in ('subchain_steps', 'direct_fraction', 'drag', 'temperature')}
    target['ranks'] = ranks
    has_chains = any((output/'chains').glob('delayed.*.txt'))
    if has_chains and not resume:
        raise ValueError('Native-corrected chains exist: resume without changing their target')
    if manifest.exists():
        old = json.loads(manifest.read_text())
        if resume and any(old.get(k) != v for k,v in target.items()):
            raise ValueError('Cannot resume changed native target, weights, sampler or kernel')
    elif has_chains:
        raise ValueError('Cannot resume native-corrected chains without provenance')
    atomic_json(manifest, dict(**target, config=load_config(work/f'configs/{survey}_{model}.json'),
        resume=resume, note='Failed global emulator validation is retained. The network supplies proposals only; every accepted state has a native likelihood.'))


def verify_delayed_target(work, survey, model):
    target = delayed_target(work, survey, model)
    previous = json.loads((work/survey/model/'run-delayed.json').read_text())
    if any(previous.get(k) != v for k,v in target.items()):
        raise ValueError('Native-corrected chain target or implementation changed')
    return previous


def chain_hashes(output):
    return {p.name:sha256(p) for p in sorted((output/'chains').glob('delayed.*.txt'))}


def audit(work, survey, model, samples=64, workers=1):
    target = verify_delayed_target(work, survey, model)
    output = work/survey/model
    config = load_config(work/f'configs/{survey}_{model}.json')
    data = work/f'data/{survey}_pk.npz'
    names = list(config['parameters'])
    tables = []
    for path in sorted((output/'chains').glob('delayed.*.txt')):
        with path.open() as stream:
            header = stream.readline().lstrip('#').split()
        table = np.atleast_2d(np.loadtxt(path))
        table = table[int(.3*len(table)):]
        tables.append(np.column_stack([table[:,[header.index(n) for n in names]],
            table[:,header.index('weight')], table[:,header.index('minuslogpost')]]))
    if len(tables) != target['ranks']:
        raise ValueError('Audit needs all independent native-corrected chains')
    table = np.concatenate(tables)
    probabilities = table[:,-2]/table[:,-2].sum()
    chosen = np.random.default_rng(20261128).choice(len(table), samples, replace=True, p=probabilities)
    selected = table[chosen]
    truth = np.array(list(predictions(config, data, selected[:,:len(names)], workers)))
    measurement = Measurement(data, config)
    prior = -sum(np.log(p['max']-p['min']) for p in config['parameters'].values())
    recomputed = np.array([measurement.logp(y)+prior for y in truth])
    difference = recomputed+selected[:,-1]
    passed = bool(np.isfinite(difference).all() and np.max(np.abs(difference)) < 1e-7)
    np.savez_compressed(output/'native-audit.npz', X=selected[:,:len(names)],
                        prediction=truth, stored_logpost=-selected[:,-1], recomputed_logpost=recomputed)
    atomic_json(output/'native-audit.json', dict(passed=passed, samples=samples,
        identity=target['target_identity'], model_sha256=target['model_sha256'],
        sampler_sha256=target['sampler_sha256'], chain_sha256=chain_hashes(output),
        max_abs_recomputed_logpost_difference=float(np.max(np.abs(difference))),
        limit=1e-7, posterior_target='direct',
        scope='Independent native reconstruction of stored posterior values; no emulator error approximation'))
    if not passed:
        raise RuntimeError('Stored native posterior values failed independent reconstruction')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--work', type=Path, required=True)
    parser.add_argument('--freeze', action='store_true')
    parser.add_argument('--survey')
    parser.add_argument('--model', choices=['fast', 'full'])
    parser.add_argument('--samples', type=int, default=64)
    parser.add_argument('--workers', type=int, default=1)
    args = parser.parse_args()
    if args.freeze:
        print(freeze_sampler(args.work.resolve()))
    else:
        if not args.survey or not args.model:
            parser.error('Audit requires --survey and --model')
        audit(args.work.resolve(), args.survey, args.model, args.samples, args.workers)


if __name__ == '__main__':
    main()

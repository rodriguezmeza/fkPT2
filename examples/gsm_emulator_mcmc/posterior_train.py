#!/usr/bin/env python3
"""Train a posterior-whitened CMASS surrogate, validate tails, optionally fit.

The completed direct chain chooses the design, never the measurement vector.
Each new target is a fresh native CLASS/GSM calculation. All inference priors
remain intact; a fixed posterior ellipsoid controls exact direct fallback.
"""
from __future__ import annotations

import argparse
import ast
import copy
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

import numpy as np

import run as example
from sample_saved import digest, write_json

PROJECT = Path(__file__).resolve().parents[2]


def geometry(points, bounds, radius):
    """Well-conditioned covariance geometry in dimensionless physical inputs."""
    unit = (points-bounds[:, 0])/np.diff(bounds, axis=1)[:, 0]
    covariance = np.cov(unit, rowvar=False)
    np.linalg.cholesky(covariance)
    return {'center': unit.mean(axis=0).tolist(),
            'precision': np.linalg.inv(covariance).tolist(), 'radius': float(radius), 'log_indices': []}


def radii(points, bounds, region):
    coordinates = np.array(points, dtype=float, copy=True)
    limits = bounds.copy()
    for j in region.get('log_indices', []):
        coordinates[:, j] = np.log(coordinates[:, j]); limits[j] = np.log(limits[j])
    difference = ((coordinates-limits[:, 0])/np.diff(limits, axis=1)[:, 0]
                  - np.asarray(region['center']))
    return np.sqrt(np.maximum(0., np.einsum('ni,ij,nj->n', difference, region['precision'], difference)))


def design_points(posterior, bounds, old_region, *, samples, seed, radius=5.5, shell_radius=6.5):
    """Posterior/core, previous fallback, inflated Gaussian and Sobol-shell mix."""
    from scipy.special import ndtri
    from scipy.stats import qmc
    if samples < 24 or radius <= 0 or shell_radius < radius:
        raise ValueError('Use >=24 samples and positive, ordered trust/shell radii')
    dimension = posterior.shape[1]
    region = geometry(posterior, bounds, radius)
    widths = np.diff(bounds, axis=1)[:, 0]
    center = np.asarray(region['center'])
    factor = np.linalg.cholesky(np.linalg.inv(np.asarray(region['precision'])))
    population = (posterior-bounds[:, 0])/widths
    previous_tail = population[radii(posterior, bounds, old_region) > old_region['radius']]
    if not len(previous_tail): previous_tail = population
    rng = np.random.default_rng([seed, 0x504f5354])
    sobol = qmc.Sobol(d=dimension+1, scramble=True, seed=seed)
    counts = [samples//4, samples//4, samples//3]
    counts += [samples-sum(counts)]
    points, labels = [], []
    for kind, count in zip(['posterior_core', 'previous_fallback', 'gaussian_tail', 'sobol_shell'], counts):
        accepted = []
        for _ in range(2048):
            batch = 1024
            if kind in ('posterior_core', 'previous_fallback'):
                source = population if kind == 'posterior_core' else previous_tail
                draws = source[rng.integers(len(source), size=batch)] + .2*rng.normal(size=(batch, dimension)) @ factor.T
            elif kind == 'gaussian_tail':
                draws = center + 1.8*rng.normal(size=(batch, dimension)) @ factor.T
            else:
                unit = sobol.random(batch)
                normal = ndtri(np.clip(unit[:, :dimension], 1e-12, 1-1e-12))
                direction = normal/np.linalg.norm(normal, axis=1)[:, None]
                inner = min(4., radius*.75)
                length = (inner**dimension + unit[:, -1]*(shell_radius**dimension-inner**dimension))**(1/dimension)
                draws = center + (direction*length[:, None]) @ factor.T
            valid = np.all((draws >= 0.) & (draws <= 1.), axis=1)
            physical = bounds[:, 0] + draws[valid]*widths
            physical = physical[radii(physical, bounds, region) <= shell_radius]
            accepted.extend(physical)
            if len(accepted) >= count: break
        if len(accepted) < count:
            raise ValueError(f'Cannot populate {kind} within the prior and design envelope')
        points.extend(accepted[:count]); labels.extend([kind]*count)
    points = np.asarray(points)
    if len(np.unique(points, axis=0)) != samples: raise ValueError('Duplicate design points')
    return points, np.asarray(labels), region


def target_function_hash(path):
    source = Path(path).read_text()
    tree = ast.parse(source)
    node = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'compute_gsm_from_class')
    return hashlib.sha256(ast.get_source_segment(source, node).encode()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--reference', type=Path, default=PROJECT/'work/boss_dr12/cmass_ngc_long')
    parser.add_argument('--output', type=Path, default=PROJECT/'work/boss_dr12/cmass_posterior_training')
    parser.add_argument('--comparison', type=Path, default=PROJECT/'work/boss_dr12/cmass_ngc_whitened')
    parser.add_argument('--module-dir', type=Path)
    parser.add_argument('--reuse-targets', type=Path, help='Original observed-vector training dataset to reuse')
    parser.add_argument('--samples', type=int, default=6144)
    parser.add_argument('--validation-samples', type=int, default=384)
    parser.add_argument('--workers', type=int, default=8)
    parser.add_argument('--seed', type=int, default=20261128)
    parser.add_argument('--radius', type=float, default=5.5)
    parser.add_argument('--shell-radius', type=float, default=6.5)
    parser.add_argument('--layers', type=int, nargs='+', default=[128, 128, 128])
    parser.add_argument('--epochs', type=int, default=2500)
    parser.add_argument('--run-mcmc', action='store_true')
    parser.add_argument('--steps', type=int, default=12800)
    parser.add_argument('--burn', type=int, default=2000)
    parser.add_argument('--chains', type=int, default=8)
    args = parser.parse_args()
    reference, output = args.reference.resolve(), args.output.resolve()
    if reference == output: parser.error('Preserve the reference directory')
    output.mkdir(parents=True, exist_ok=True)
    old = json.loads((reference/'summary.json').read_text())
    module_dir = (args.module_dir or Path(old['provenance']['solver_binary']).parent).resolve()
    sys.path.insert(0, str(module_dir)); import fkpt2
    from fkpt2_emulator import generate_dataset, train_dataset
    from fkpt2_observation import SurveyObservation, ObservedLikelihood, ObservedModel
    from fkpt2_survey_data import SurveyData
    if digest(fkpt2.__file__) != old['provenance']['solver_sha256']:
        raise ValueError('Native CLASS/GSM binary differs from the reference')
    for name, key in [('fkpt2_observation.py', 'observation_code_sha256'), ('fkpt2_survey_data.py', 'survey_data_code_sha256')]:
        if digest(PROJECT/'python'/name) != old['provenance'][key]: raise ValueError(f'Likelihood differs: {name}')
    if target_function_hash(PROJECT/'python/fkpt2_emulator.py') != target_function_hash(reference/'source_snapshots/python/fkpt2_emulator.py'):
        raise ValueError('Direct CLASS/GSM entry point differs from the reference')
    config = copy.deepcopy(old['configuration'])
    names = old['parameter_names']; bounds = np.asarray(list(config['inference_parameters'].values()))
    with np.load(reference/'direct_chain.npz', allow_pickle=False) as f:
        posterior = f['chain'][:, int(f['burn']):].reshape(-1, len(names))
        direct_logp = f['log_probability'][:, int(f['burn']):].ravel()
    points, groups, region = design_points(posterior, bounds, config['emulator_trust_region'],
        samples=args.samples, seed=args.seed, radius=args.radius, shell_radius=args.shell_radius)
    reused_dataset = (args.reuse_targets or reference.parent/'cmass_ngc_final/training_observed.npz').resolve()
    identity = {'reference_chain_sha256': digest(reference/'direct_chain.npz'),
        'native_sha256': digest(fkpt2.__file__), 'workflow_sha256': digest(PROJECT/'python/fkpt2_emulator.py'),
        'driver_sha256': digest(__file__), 'samples': args.samples, 'validation_samples': args.validation_samples,
        'seed': args.seed, 'radius': args.radius, 'shell_radius': args.shell_radius,
        'layers': args.layers, 'epochs': args.epochs,
        'reused_dataset_sha256': digest(reused_dataset),
        'design_sha256': hashlib.sha256(points.astype('<f8').tobytes()).hexdigest()}
    identity_path = output/'training_identity.json'
    if identity_path.exists() and json.loads(identity_path.read_text()) != identity:
        raise ValueError('Different preparation identity; choose a new output directory')
    write_json(identity_path, identity)
    np.savez_compressed(output/'design.npz', X=points, group=groups, parameter_names=names,
                        trust_region=json.dumps(region), reference_chain_sha256=identity['reference_chain_sha256'])
    ledger_path = output/'preparation_times.json'
    ledger = json.loads(ledger_path.read_text()) if ledger_path.exists() else {}
    def stage(name, function):
        started = time.perf_counter(); completed = False
        print(f'Starting preparation stage: {name}', flush=True)
        try:
            value = function(); completed = True; return value
        finally:
            entry = ledger.setdefault(name, {'seconds': 0., 'attempts': []})
            elapsed = time.perf_counter()-started; entry['seconds'] += elapsed
            entry['attempts'].append({'seconds': elapsed, 'completed': completed})
            write_json(ledger_path, ledger)
    design = dict(config['design'], parameters=config['inference_parameters'])
    design.pop('sampling', None)
    os.environ['OMP_NUM_THREADS'] = str(config.get('class_threads', 4))
    os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
    stage('target_generation', lambda: generate_dataset(design, output/'fresh_raw.npz', samples=len(points),
        seed=args.seed, workers=args.workers, sample_points=points))
    config['survey_data']['path'] = str(output/'survey_input.npz')
    if not (output/'survey_input.npz').exists(): shutil.copy2(reference/'survey_input.npz', output/'survey_input.npz')
    survey = SurveyData(config['survey_data'])
    if survey.sha256 != old['survey_data']['sha256']: raise ValueError('Measurement bundle differs')
    operator = SurveyObservation(design, config['observation_operator']); survey.validate_operator(operator)
    if not (output/'training_observed.npz').exists():
        def observed_targets():
            with np.load(output/'fresh_raw.npz', allow_pickle=False) as f:
                x, raw, metadata = f['X'], f['y'], json.loads(str(f['metadata']))
            observed = np.array([operator.apply(y, p) for p, y in zip(x, raw)])
            # The original 1,024 labelled targets are a separate archived artifact.
            original_training = reused_dataset
            with np.load(original_training, allow_pickle=False) as f:
                old_x, old_y = f['X'], f['y']
                if (f['param_columns'].tolist() != names or not np.array_equal(f['bounds'], bounds) or
                    not np.array_equal(f['s'], survey.s) or tuple(f['ells']) != tuple(survey.ells)):
                    raise ValueError('Reused targets have different coordinates or measurement bins')
            all_x, all_y = np.vstack([old_x, x]), np.vstack([old_y, observed])
            metadata.update(observable='gsm', ap_in_training=True,
                posterior_source_sha256=identity['reference_chain_sha256'], posterior_design=identity,
                reused_targets=len(old_x), reused_dataset_sha256=digest(original_training))
            np.savez_compressed(output/'training_observed.npz', X=all_x, y=all_y, bounds=bounds,
                param_columns=names, s=survey.s, ells=survey.ells, metadata=json.dumps(metadata))
        stage('observation_conversion', observed_targets)
    if not (output/'gsm.fkem').exists():
        stage('training', lambda: train_dataset(output/'training_observed.npz', output/'gsm.fkem',
            layers=tuple(args.layers), activation='gated', seed=args.seed, epochs=args.epochs,
            patience=200, batch_size=128, learning_rates=(.003, .001, .0003, .0001, .00003, .00001), whiten_inputs=True))
    # A separately seeded stress design never enters normalization, training or early stopping.
    stress, _, _ = design_points(posterior, bounds, old['configuration']['emulator_trust_region'],
        samples=args.validation_samples, seed=args.seed+1, radius=args.radius, shell_radius=args.radius)
    stage('stress_generation', lambda: generate_dataset(design, output/'stress_raw.npz', samples=len(stress),
        seed=args.seed+1, workers=args.workers, sample_points=stress))
    def validate():
        raw_model = fkpt2.Emulator(output/'gsm.fkem')
        whitener = np.linalg.solve(np.linalg.cholesky(survey.covariance), np.eye(len(survey.data)))
        validation = {}
        with np.load(output/'gsm.test.npz', allow_pickle=False) as f:
            held_x, held_y = f['X'], f['truth']
        with np.load(output/'stress_raw.npz', allow_pickle=False) as f:
            stress_y = np.array([operator.apply(y, p) for p, y in zip(f['X'], f['y'])])
        for label, x, y in [('heldout', held_x, held_y), ('stress', stress, stress_y)]:
            error = (raw_model.predict(x)-y) @ whitener.T
            distance = np.sum(error**2, axis=1)
            inside = radii(x, bounds, region) <= region['radius']
            validation[label] = {'samples': len(x), 'inside_trust': int(inside.sum()),
                'maximum_squared_covariance_distance': float(distance.max()),
                'maximum_trusted_squared_covariance_distance': float(distance[inside].max()),
                'mean_trusted_squared_covariance_distance': float(distance[inside].mean())}
        likelihood = ObservedLikelihood(raw_model, survey.data, survey.covariance, config['survey_data']['likelihood'], config['priors'])
        exact = ObservedLikelihood(ObservedModel(example.DirectGSM(design), operator), survey.data, survey.covariance,
                                  config['survey_data']['likelihood'], config['priors'])
        indices = np.random.default_rng(args.seed+2).choice(len(posterior), size=4, replace=False)
        replay = max(abs(exact(posterior[i])-direct_logp[i]) for i in indices)
        if replay > 1e-8: raise ValueError(f'Reference direct density replay failed: {replay}')
        inside = radii(posterior, bounds, region) <= region['radius']
        ratio = np.zeros(len(posterior))
        ratio[inside] = np.array([likelihood(p)-d for p, d in zip(posterior[inside], direct_logp[inside])])
        weights = np.exp(ratio-ratio.max())
        shift = (weights @ posterior/weights.sum()-posterior.mean(axis=0))/posterior.std(axis=0, ddof=1)
        np.savez_compressed(output/'reference_reweighting.npz', log_ratio=ratio, inside_trust=inside)
        validation.update(reference_draws=len(posterior), reference_fallback_fraction=float((~inside).mean()),
            reference_density_replay_max_error=float(replay),
            reweighted_mean_shifts_sigma=dict(zip(names, shift.tolist())),
            maximum_absolute_reweighted_mean_shift_sigma=float(np.max(np.abs(shift))))
        validation['passed'] = bool(all(validation[k]['maximum_trusted_squared_covariance_distance'] < .1
                                     for k in ['heldout', 'stress']) and np.max(np.abs(shift)) < .02)
        write_json(output/'pre_sampling_validation.json', validation)
        print('Candidate validation: '+json.dumps(validation), flush=True)
        if not validation['passed']: raise ValueError('New surrogate failed independent coverage/likelihood validation')
        return validation
    validation = stage('validation', validate)
    config.update(design=design, emulator_trust_region=region,
                  posterior_training={'identity': identity, 'design': 'posterior_and_tail_mixture', 'whiten_inputs': True})
    preparation = sum(stage['seconds'] for stage in ledger.values())
    report = copy.deepcopy(old)
    report.update(configuration=config, posterior={}, comparison={},
                  scope='Prepared posterior-whitened model; production fits belong in the comparison directory')
    report['accuracy'] = {'heldout_samples': validation['heldout']['inside_trust'],
        'heldout_max_delta_chi2': validation['heldout']['maximum_trusted_squared_covariance_distance']}
    report['runtime'].update(preparation_seconds=preparation,
        preparation_scope='Current posterior-based preparation; historical posterior acquisition reported separately',
        generation_seconds=ledger['target_generation']['seconds'], training_seconds=ledger['training']['seconds'],
        training_targets_reused=int(len(np.load(reused_dataset, allow_pickle=False)['X'])),
        current_generation_seconds=ledger['target_generation']['seconds'],
        current_training_seconds=ledger['training']['seconds'], preparation_components=ledger,
        posterior_source_mcmc_seconds=old['runtime']['direct_mcmc_seconds'],
        posterior_source_preparation_seconds=old['runtime']['preparation_seconds'])
    report['provenance'].update(emulator_workflow_sha256=digest(PROJECT/'python/fkpt2_emulator.py'),
        preparation_driver_sha256=digest(__file__), posterior_reference_chain_sha256=identity['reference_chain_sha256'])
    report['checks'].update(heldout_max_delta_chi2_below_0_1=True)
    write_json(output/'summary.json', report); write_json(output/'configuration.json', config)
    for name in ['observation.npz', 'observation_operator.npz', 'observation_stages.npz']:
        shutil.copy2(reference/name, output/name)
    write_json(output/'artifact_sha256.json', {name: digest(output/name) for name in
        ['gsm.fkem', 'gsm.json', 'survey_input.npz', 'training_observed.npz', 'fresh_raw.npz', 'stress_raw.npz']})
    print(f'Prepared model in {output}; current preparation {preparation:.3f} s', flush=True)
    if args.run_mcmc:
        subprocess.run([sys.executable, str(Path(__file__).with_name('sample_saved.py')),
            '--baseline', str(output), '--output', str(args.comparison.resolve()), '--module-dir', str(module_dir),
            '--chains', str(args.chains), '--workers', str(args.workers), '--steps', str(args.steps),
            '--burn', str(args.burn), '--seed', str(args.seed), '--checkpoint-steps', '1000'], check=True)


if __name__ == '__main__': main()

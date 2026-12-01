#!/usr/bin/env python3
"""Check GSM numerical refinement and (optionally) posterior surrogate errors.

This is additional validation, timed separately from the fit benchmark.
It does not turn a solver/emulator agreement check into a theory-systematics test.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import time

import numpy as np

PROJECT = Path(__file__).resolve().parents[2]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config', type=Path, default=Path(__file__).with_name('cmass_ngc.json'))
    p.add_argument('--module-dir', type=Path, required=True)
    p.add_argument('--comparison', type=Path, help='Completed run directory, including its configuration and chains')
    p.add_argument('--samples', type=int, default=32)
    p.add_argument('--output', type=Path, default=PROJECT/'work/boss_dr12/cmass_additional_validation.json')
    args = p.parse_args()
    if args.samples < 1: p.error('--samples must be positive')
    config_path = args.comparison/'configuration.json' if args.comparison else args.config
    config = json.loads(config_path.read_text())
    config['survey_data']['path'] = str((config_path.resolve().parent/config['survey_data']['path']).resolve())
    if args.comparison and (args.comparison/'survey_input.npz').exists():
        config['survey_data']['path'] = str((args.comparison/'survey_input.npz').resolve())
    design = dict(config['design'], parameters=config.get('inference_parameters',config['design']['parameters']))
    sys.path[:0] = [str(args.module_dir.resolve()), str(PROJECT/'python')]
    import fkpt2
    spec = importlib.util.spec_from_file_location('gsm_example', Path(__file__).with_name('run.py'))
    example = importlib.util.module_from_spec(spec); spec.loader.exec_module(example)
    from fkpt2_survey_data import SurveyData
    from fkpt2_observation import HybridModel, ObservedModel, SurveyObservation
    survey = SurveyData(config['survey_data'])
    operator = SurveyObservation(design, config['observation_operator'])
    survey.validate_operator(operator)
    if args.comparison and (args.comparison/'summary.json').exists():
        original = json.loads((args.comparison/'summary.json').read_text())['survey_data']['sha256']
        if survey.sha256 != original:
            raise ValueError('Validation input differs from the measurement bundle used in the fit')
    white = np.linalg.solve(np.linalg.cholesky(survey.covariance), np.eye(len(survey.data)))
    distance = lambda difference: float(np.sum((white@difference)**2))
    points = {'pilot':np.asarray(config['validation_theta'])}
    if args.comparison:
        with np.load(args.comparison/'direct_chain.npz', allow_pickle=False) as d:
            retained = d['chain'][:, int(d['burn']):].reshape((-1, len(points['pilot'])))
        points['direct_posterior_median'] = np.median(retained, axis=0)
    variants = {'baseline':{}, 'streaming':{'gsm_sizeyT':320, 'gsm_NGL':64},
        'support':{'rmax':350, 'Nr':350, 'gsm_width':150, 'gsm_sizeyT':240},
        'CLPT':{'Nr':500, 'nquadSteps':600, 'clpt_Nk':320, 'NqperLogDecade':200, 'Nk_qFunctionsQuad':2400},
        'combined':{'Nr':500, 'nquadSteps':600, 'clpt_Nk':320, 'NqperLogDecade':200,
                    'Nk_qFunctionsQuad':2400, 'gsm_sizeyT':320, 'gsm_NGL':64}}
    result = {'scope':'Numerical refinement and C-surrogate validation for the stated GSM model; '
                       'not a validation of theory/observational systematics',
              'covariance_policy':'Unscaled supplied sample covariance (conservative relative to Hartlap precision)',
              'survey_input_sha256':survey.sha256,
              'solver_binary_sha256':hashlib.sha256(Path(fkpt2.__file__).read_bytes()).hexdigest(),
              'numerical_refinement':{}}
    start = time.perf_counter()
    for label, theta in points.items():
        checks = {}; baseline = None
        for variant, settings in variants.items():
            variant_design = copy.deepcopy(design); variant_design['fixed'].update(settings)
            t = time.perf_counter()
            prediction = ObservedModel(example.DirectGSM(variant_design), operator).predict(theta)
            if baseline is None: baseline = prediction
            checks[variant] = {'settings':settings, 'seconds':time.perf_counter()-t,
                              'squared_covariance_distance':distance(prediction-baseline),
                              'maximum_absolute_difference':float(np.max(np.abs(prediction-baseline)))}
        result['numerical_refinement'][label] = {'theta':theta.tolist(), 'checks':checks}
        print(f'{label}: combined refinement distance={checks["combined"]["squared_covariance_distance"]:.6g}', flush=True)
    if args.comparison:
        direct = ObservedModel(example.DirectGSM(design), operator)
        emulator = fkpt2.Emulator(args.comparison/'gsm.fkem')
        result['emulator_sha256'] = hashlib.sha256((args.comparison/'gsm.fkem').read_bytes()).hexdigest()
        if not config.get('emulate_observed'): emulator = ObservedModel(emulator, operator)
        hybrid = HybridModel(emulator, direct, np.asarray(list(design['parameters'].values())),
                             config.get('emulator_trust_region'))
        rng = np.random.default_rng(20261201)
        sample = retained[rng.choice(len(retained), size=min(args.samples, len(retained)), replace=False)]
        errors, likelihood_differences, fallback = [], [], []
        for theta in sample:
            before = direct.evaluations
            prediction = hybrid.predict(theta)
            fallback.append(direct.evaluations > before)
            truth = direct.predict(theta)
            errors.append(distance(prediction-truth))
            # Priors cancel at identical theta. Report emulator minus direct log L.
            likelihood_differences.append(-.5*survey.likelihood['precision_scale']*
                (distance(prediction-survey.data)-distance(truth-survey.data)))
        result['posterior_spot_checks'] = {'theta':sample.tolist(), 'samples':len(sample),
            'direct_fallback':fallback, 'squared_covariance_distances':errors,
            'mean_squared_covariance_distance':float(np.mean(errors)),
            'maximum_squared_covariance_distance':float(max(errors)),
            'emulator_minus_direct_log_likelihood':likelihood_differences,
            'maximum_absolute_log_likelihood_difference':float(np.max(np.abs(likelihood_differences)))}
    result['additional_validation_seconds'] = time.perf_counter()-start
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False)+'\n')
    print(f'Saved {args.output}', flush=True)


if __name__ == '__main__':
    main()

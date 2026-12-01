#!/usr/bin/env python3
"""Fit a direct-GSM local pilot and optionally prepare a CMASS training profile.

The pilot locates a useful training region; it is not a posterior constraint.
The full inference bounds are retained, with direct GSM outside the trust region.
Requires SciPy in addition to the main example's dependencies.
"""
from __future__ import annotations

import argparse
import copy
import importlib.util
import json
from pathlib import Path
import sys
import time

import numpy as np
from scipy.optimize import least_squares

PROJECT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=Path(__file__).with_name('cmass_ngc.json'))
    parser.add_argument('--module-dir', type=Path, required=True)
    parser.add_argument('--output', type=Path, default=PROJECT/'work/boss_dr12/cmass_pilot.json')
    parser.add_argument('--write-config', type=Path,
                        help='Write a fitting configuration with this pilot, targeted design and shared proposal')
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    config['survey_data']['path'] = str((args.config.resolve().parent/config['survey_data']['path']).resolve())
    # Import the requested extension before run.py adds the source Python path.
    sys.path[:0] = [str(args.module_dir.resolve()), str(PROJECT/'python')]
    import fkpt2  # noqa: F401
    spec = importlib.util.spec_from_file_location('gsm_example', Path(__file__).with_name('run.py'))
    example = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(example)
    from fkpt2_observation import SurveyObservation
    from fkpt2_survey_data import SurveyData

    survey = SurveyData(config['survey_data'])
    if survey.likelihood['kind'] not in ('gaussian', 'hartlap'):
        raise ValueError('This least-squares pilot requires Gaussian or Hartlap covariance policy')
    operator = SurveyObservation(config['design'], config['observation_operator'])
    survey.validate_operator(operator)
    direct = example.DirectGSM(config['design'])
    bounds = direct.bounds.copy()
    names = list(direct.names)
    log_indices = [i for i, name in enumerate(names)
                   if config.get('priors', {}).get(name, {}).get('kind') == 'log_uniform']
    space = bounds.copy()
    space[log_indices] = np.log(space[log_indices])
    width = np.diff(space, axis=1)[:, 0]

    def decode(unit):
        theta = space[:, 0]+unit*width
        theta[log_indices] = np.exp(theta[log_indices])
        return theta

    initial = np.asarray(config.get('validation_theta', decode(np.full(len(names), .5))), dtype=float)
    unit = initial.copy()
    unit[log_indices] = np.log(unit[log_indices])
    unit = np.clip((unit-space[:, 0])/width, 1e-5, 1-1e-5)
    white = np.linalg.solve(np.linalg.cholesky(survey.covariance), np.eye(len(survey.data)))
    white *= np.sqrt(survey.likelihood.get('precision_scale', 1.))
    gaussian = [(names.index(name), prior['mean'], prior['sigma'])
                for name, prior in config.get('priors', {}).items() if prior['kind'] == 'gaussian']
    started = time.perf_counter()

    def residual(candidate):
        theta = decode(candidate)
        prediction = operator.apply(direct.predict(theta), theta)
        result = np.r_[white@(prediction-survey.data),
                       [(theta[i]-mean)/sigma for i, mean, sigma in gaussian]]
        if direct.evaluations % 10 == 0:
            print(f'Pilot: {direct.evaluations} direct calls, {time.perf_counter()-started:.1f} s, '
                  f'chi2 including Gaussian priors={result@result:.3f}', flush=True)
        return result

    fit = least_squares(residual, unit, bounds=(np.full(len(names), 1e-5), np.full(len(names), 1-1e-5)),
                        diff_step=1e-3, ftol=1e-5, xtol=1e-5, gtol=1e-4, max_nfev=60)
    theta = decode(fit.x)
    cov_unit = np.linalg.pinv(fit.jac.T@fit.jac)
    cov_unit = (cov_unit+cov_unit.T)/2
    derivative = width.copy()
    derivative[log_indices] *= theta[log_indices]
    covariance = cov_unit*derivative[:, None]*derivative[None, :]
    result = {'theta':theta.tolist(), 'sigma':np.sqrt(np.diag(covariance)).tolist(),
              'covariance':covariance.tolist(), 'unit_covariance':cov_unit.tolist(),
              'unit_theta':fit.x.tolist(), 'success':bool(fit.success), 'message':str(fit.message),
              'chi2_including_bbn':float(fit.fun@fit.fun), 'evaluations':direct.evaluations,
              'seconds':time.perf_counter()-started, 'parameter_names':names,
              'scope':'Local least-squares profile for design/proposal calibration; not posterior errors'}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False)+'\n')
    if not fit.success:
        raise RuntimeError(f'Pilot did not converge; inspect {args.output}')
    if args.write_config:
        profile = copy.deepcopy(config)
        profile['pilot_seconds'] = result['seconds']
        profile['validation_theta'] = result['theta']
        profile['design']['sampling'] = {'kind':'gaussian_unit', 'center':fit.x.tolist(),
            'covariance':(1.3**2*cov_unit).tolist(), 'log_indices':log_indices}
        profile['inference_parameters'] = copy.deepcopy(profile['design']['parameters'])
        profile['emulator_trust_region'] = {'center':fit.x.tolist(), 'precision':np.linalg.inv(cov_unit).tolist(),
                                           'log_indices':log_indices, 'radius':4.5}
        rng = np.random.default_rng(config['mcmc']['seed'])
        factor = np.linalg.cholesky(cov_unit)
        initial_states = []
        for _ in range(100000):
            candidate = fit.x+.15*factor@rng.normal(size=len(names))
            if np.all((candidate > 0) & (candidate < 1)):
                initial_states.append(decode(candidate).tolist())
            if len(initial_states) == config['mcmc']['chains']:
                break
        if len(initial_states) != config['mcmc']['chains']:
            raise RuntimeError('Could not initialize the chains inside the full prior bounds')
        profile['mcmc']['initial'] = initial_states
        # Finite prior widths bound the very weak b2/dispersion directions.
        unit_proposal = 2.38**2/len(names)*np.linalg.inv(np.linalg.inv(cov_unit)+12*np.eye(len(names)))
        proposal = unit_proposal*derivative[:,None]*derivative[None,:]
        coordinate_derivative = np.ones(len(names))
        for name, kind in profile['mcmc'].get('transforms', {}).items():
            j = names.index(name)
            coordinate_derivative[j] = 1/(theta[j]+(1. if kind == 'log1p' else 0.))
        proposal *= coordinate_derivative[:,None]*coordinate_derivative[None,:]
        profile['mcmc']['proposal'] = ((proposal+proposal.T)/2).tolist()
        profile['mcmc']['schedule'] = 'independent_chains'
        args.write_config.parent.mkdir(parents=True, exist_ok=True)
        args.write_config.write_text(json.dumps(profile, indent=2, allow_nan=False)+'\n')
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()

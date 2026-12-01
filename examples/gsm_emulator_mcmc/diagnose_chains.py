#!/usr/bin/env python3
"""Independent ArviZ rank R-hat, bulk/tail ESS and quantile Monte Carlo errors.

Requires ArviZ (the verification used 0.22.0). This optional postprocessing
does not change chains, parameter priors, model predictions or benchmark times.
"""
import argparse
import hashlib
import json
from pathlib import Path

import arviz as az
import numpy as np


def diagnose(path):
    with np.load(path, allow_pickle=False) as data:
        chain = data['chain'][:, int(data['burn']):]
        names = data['parameter_names'].tolist()
    if chain.ndim != 3 or chain.shape[2] != len(names) or not np.all(np.isfinite(chain)):
        raise ValueError('Expected finite physical samples with shape (chains, draws, parameters)')
    result = {}
    def finite(value):
        scalar = np.asarray(value).item()
        return float(scalar) if np.isfinite(scalar) else None
    for j, name in enumerate(names):
        values = chain[:,:,j]
        result[name] = {'rank_rhat':finite(az.rhat(values, method='rank')),
            'bulk_ess':finite(az.ess(values, method='bulk')), 'tail_ess':finite(az.ess(values, method='tail')),
            'mean_mcse':finite(az.mcse(values, method='mean')),
            'median_mcse':finite(az.mcse(values, method='median')),
            'q16_mcse':finite(az.mcse(values, method='quantile', prob=.16)),
            'q84_mcse':finite(az.mcse(values, method='quantile', prob=.84)),
            'median':float(np.median(values)), 'std':float(np.std(values,ddof=1))}
    return {'chain_sha256':hashlib.sha256(Path(path).read_bytes()).hexdigest(),
            'chains':chain.shape[0], 'retained_per_chain':chain.shape[1], 'parameters':result}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--comparison', type=Path, required=True)
    p.add_argument('--methods', nargs='+', choices=['direct','emulator'], default=['direct','emulator'])
    p.add_argument('--output', type=Path)
    args = p.parse_args()
    methods = {name:diagnose(args.comparison/f'{name}_chain.npz') for name in args.methods}
    summary_path=args.comparison/'summary.json'
    common = (json.loads(summary_path.read_text()).get('sampler',{}).get('common_random_numbers',True)
              if summary_path.exists() else True)
    report = {'arviz_version':az.__version__, 'methods':methods,
              'rhat_definition':'Rank-normalized split R-hat, including folded scale check',
              'sources':['https://python.arviz.org/en/v0.22.0/api/generated/arviz.rhat.html',
                         'https://python.arviz.org/en/v0.22.0/api/generated/arviz.ess.html'],
              'comparison':{},
              'common_random_numbers':common,
              'mcse_comparison_note':('Quadrature sums omit covariance between chains using common random numbers; '
                                     'they are descriptive Monte Carlo error scales, not a hypothesis test.' if common else
                                     'Methods use independent random streams; quadrature sums estimate the error '
                                     'of differences conditional on sufficient MCMC convergence.')}
    if 'direct' in methods and 'emulator' in methods:
        for name, direct in methods['direct']['parameters'].items():
            emulator = methods['emulator']['parameters'][name]
            error = float(np.hypot(direct['median_mcse'], emulator['median_mcse'])) if (
                direct['median_mcse'] is not None and emulator['median_mcse'] is not None) else None
            shift = emulator['median']-direct['median']
            report['comparison'][name] = {'median_difference':shift, 'combined_median_mcse':error,
                'difference_in_combined_median_mcse':shift/error if error else None,
                'difference_in_direct_sigma':shift/direct['std'] if direct['std'] > 0 else None}
    for name, entry in methods.items():
        values = entry['parameters'].values()
        entry['maximum_rank_rhat'] = max((v['rank_rhat'] for v in values if v['rank_rhat'] is not None),default=None)
        entry['minimum_bulk_ess'] = min((v['bulk_ess'] for v in values if v['bulk_ess'] is not None),default=None)
        entry['minimum_tail_ess'] = min((v['tail_ess'] for v in values if v['tail_ess'] is not None),default=None)
        print(name, 'max rank Rhat:',entry['maximum_rank_rhat'],
              'min bulk/tail ESS:',entry['minimum_bulk_ess'],entry['minimum_tail_ess'])
    output = args.output or args.comparison/'convergence_arviz.json'
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
    print(f'Saved {output}')


if __name__ == '__main__':
    main()

#!/usr/bin/env python3
"""Short training-to-Cobaya check at beta0=0; no convergence/constraint claim."""
import argparse
import json
import os
from pathlib import Path
import shutil
import time

from run import ROOT, main as workflow, profile
from fkpt2_inference import atomic_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-work', type=Path, default=ROOT/'work/symmetron_mcmc')
    parser.add_argument('--work', type=Path, default=ROOT/'work/symmetron_smoke')
    args = parser.parse_args()
    work = args.work.resolve()
    if work.exists():
        raise ValueError('Use a new smoke-test work directory; existing outputs are preserved')
    os.environ['COBAYA_NOMPI'] = '1'
    os.environ['MPLBACKEND'] = 'Agg'
    os.environ.setdefault('MPLCONFIGDIR', str(work/'matplotlib-cache'))
    Path(os.environ['MPLCONFIGDIR']).mkdir(parents=True, exist_ok=True)
    (work/'data').mkdir(parents=True, exist_ok=True)
    results = {}
    for survey in ('cmass', 'desi-lrg1'):
        shutil.copyfile(args.source_work/f'data/{survey}_pk.npz', work/f'data/{survey}_pk.npz')
        for model in ('fast', 'full'):
            original = json.loads((args.source_work/f'configs/{survey}_{model}.json').read_text())
            config = profile(survey, model, original['solver']['zout'], fixed_cosmology=True)
            config['solver'].update(b1=2., b2=.1)
            config['model_options']['beta0'] = 0.
            config['parameters'] = {'shot': dict(target='pshotp', min=-1., max=1., ref=0., proposal=.3)}
            config['training'].update(samples=24, layers=[16], epochs=600, patience=80,
                                      batch_size=16, learning_rates=[.005, .001])
            config['validation']['samples'] = 8
            config['mcmc'].update(burn_in=0, max_samples=30, learn_proposal=False)
            atomic_json(work/f'configs/{survey}_{model}.json', config)
            start = time.perf_counter()
            for stage in ('generate', 'train', 'validate', 'sample', 'analyze', 'posterior-check'):
                print(f'STAGE {survey} {model} {stage}', flush=True)
                command = [stage, '--model', model, '--survey', survey, '--work', str(work)]
                if stage == 'posterior-check':
                    command.extend(['--samples', '4'])
                workflow(command)
            output = work/survey/model
            results[survey+'-'+model] = dict(seconds=time.perf_counter()-start,
                gate=json.loads((output/'validation.json').read_text()),
                posterior_check=json.loads((output/'posterior-check-emulator.json').read_text()))
    atomic_json(work/'results.json', dict(
        scope='One-dimensional residual shot-noise check at beta0=0; 30 accepted samples per study. Tests plumbing, not nonzero-coupling emulator accuracy or convergence.',
        runs=results))


if __name__ == '__main__':
    main()

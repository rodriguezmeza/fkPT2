#!/usr/bin/env python3
"""Generate, train, validate and sample the two measured-data examples."""
import argparse
import json
import os
from pathlib import Path

from fkpt2_inference import (atomic_json, cobaya_info, generate, identity, load_config, sha256,
                             train, validate)

ROOT = Path(__file__).resolve().parents[2]


def record_run(config, data, output, backend, resume, max_samples):
    """A resumed chain must retain exactly the same posterior target."""
    output = Path(output)
    manifest = output/f'run-{backend}.json'
    target = dict(target_identity=identity(config, data), backend=backend,
                  model_sha256=sha256(output/'model.fkem') if backend == 'emulator' else None)
    chains_exist = any((output/'chains').glob(f'{backend}.*'))
    if manifest.exists():
        previous = json.loads(manifest.read_text())
        if resume and any(previous.get(key) != value for key, value in target.items()):
            raise ValueError('Cannot resume: data, theory, priors, implementation or emulator weights changed; use a new --work directory')
        if chains_exist and not resume:
            raise ValueError('Chain output exists; use --resume or a different --work directory')
    elif resume and chains_exist:
        raise ValueError('Cannot resume chains without their verified run provenance')
    atomic_json(manifest, dict(**target, config=config, data_sha256=sha256(data),
                              max_samples_override=max_samples, resume=resume,
                              interpretation='A finite max_samples run does not establish convergence.'))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=['generate', 'train', 'validate', 'yaml', 'sample', 'analyze'])
    parser.add_argument('example', choices=['gsm', 'symmetron', 'symmetron_full'])
    parser.add_argument('--config', type=Path)
    parser.add_argument('--work', type=Path, default=ROOT/'work/perlmutter')
    parser.add_argument('--data', type=Path, help='Explicit prepared survey bundle')
    parser.add_argument('--name', help='Study subdirectory, default: example name')
    parser.add_argument('--workers', type=int, default=1)
    parser.add_argument('--samples', type=int, help='Override generation/validation size')
    parser.add_argument('--max-samples', type=int, help='Cobaya accepted samples per rank; short runs are tests')
    parser.add_argument('--backend', choices=['emulator', 'direct'], default='emulator')
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--expect-mpi', type=int, help='Fail unless the communicator has exactly this many ranks')
    args = parser.parse_args(argv)
    if args.stage == 'sample':
        expected = args.expect_mpi or int(os.environ.get('SLURM_NTASKS', '1'))
        if expected > 1:
            if os.environ.get('COBAYA_NOMPI'):
                raise RuntimeError('Unset COBAYA_NOMPI for multi-rank Cobaya sampling')
            from mpi4py import MPI
            if MPI.COMM_WORLD.Get_size() != expected:
                raise RuntimeError('MPI launch mismatch: use srun with the source-built Cray mpi4py')
    config_path = (args.config or ROOT/f'hpc/perlmutter/examples/{args.example}.json').resolve()
    config = load_config(config_path)
    if (config['observable'] == 'gsm') != (args.example == 'gsm'):
        raise ValueError('Example name and configuration observable disagree')
    if args.example != 'gsm':
        expected = 'symmetronfull' if args.example == 'symmetron_full' else 'symmetron'
        if config['solver']['model'].lower() != expected:
            raise ValueError('Example name and gravity model disagree')
    work = args.work.resolve()
    data = args.data.resolve() if args.data else work/f"data/cmass_{'xi' if args.example == 'gsm' else 'pk'}.npz"
    output = work/(args.name or args.example)
    if args.stage == 'generate':
        generate(config, data, output, samples=args.samples, workers=args.workers)
    elif args.stage == 'train':
        train(config, data, output)
    elif args.stage == 'validate':
        report = validate(config, data, output, samples=args.samples, workers=args.workers)
        print(json.dumps(report, indent=2))
        if not report['passed']:
            raise SystemExit('Accuracy gate failed. Refine solver settings or increase training; see validation.json.')
    elif args.stage in ('yaml', 'sample'):
        from cobaya.yaml import yaml_dump
        info = cobaya_info(config_path, data, output, output/f'chains/{args.backend}',
                           backend=args.backend, max_samples=args.max_samples)
        if args.stage == 'yaml':
            output.mkdir(parents=True, exist_ok=True)
            (output/f'{args.backend}.yaml').write_text(yaml_dump(info))
            print(output/f'{args.backend}.yaml')
        else:
            from cobaya.run import run
            info['resume'] = args.resume
            # Only rank zero writes shared provenance. Cobaya owns its chain files.
            from cobaya.mpi import is_main_process, share_mpi
            error = None
            if is_main_process():
                try:
                    record_run(config, data, output, args.backend, args.resume, args.max_samples)
                except Exception as exception:
                    error = str(exception)
            error = share_mpi(error)
            if error:
                raise RuntimeError(error)
            run(info)
    else:
        import getdist
        from getdist import loadMCSamples
        # Keep GetDist's cache discovery inside this study, including no-cache runs.
        getdist.cache_dir = str(output/'getdist-cache')
        Path(getdist.cache_dir).mkdir(parents=True, exist_ok=True)
        chain = loadMCSamples(str(output/f'chains/{args.backend}'), no_cache=True,
                             settings={'ignore_rows': .3})
        stats = chain.getMargeStats()
        print(stats)
        (output/f'marginalized-{args.backend}.txt').write_text(str(stats))
        print('Inspect Cobaya progress/checkpoint R-1 and effective samples before interpreting constraints.')


if __name__ == '__main__':
    main()

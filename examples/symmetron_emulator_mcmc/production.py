#!/usr/bin/env python3
"""Run validated production studies, communicating MPI chains and diagnostics."""
import argparse
import copy
from datetime import datetime, timezone
import fcntl
import json
import importlib.util
import os
from pathlib import Path
import signal
import shutil
import subprocess
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT/'python'))
from fkpt2_inference import (DirectModel, atomic_json, cobaya_info, identity,
                             load_config, sha256, solver_fingerprint)
from run import SURVEYS, import_workflow


def now():
    return datetime.now(timezone.utc).isoformat()


def state(work, survey, model, stage, **details):
    atomic_json(work/f'state/{survey}_{model}.json',
                dict(survey=survey, model=model, stage=stage, updated_utc=now(), **details))
    print(f'{now()} {survey}/{model}: {stage}', flush=True)


def environment(work, threads=1):
    env = dict(os.environ)
    for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS',
                'VECLIB_MAXIMUM_THREADS', 'NUMEXPR_NUM_THREADS'):
        env[key] = str(threads)
    env['MPLBACKEND'] = 'Agg'
    env['MPLCONFIGDIR'] = str(work/'matplotlib-cache')
    runtime = Path(env.get('FKPT2_PRODUCTION_RUNTIME', work/'runtime'))
    if (runtime/'sitecustomize.py').exists():
        env['PYTHONPATH'] = str(runtime)
    env.pop('COBAYA_NOMPI', None)
    Path(env['MPLCONFIGDIR']).mkdir(parents=True, exist_ok=True)
    return env


def freeze_runtime(args):
    """Pin model binaries and Python theory code against concurrent repo edits."""
    runtime = args.work/'runtime'
    if runtime.exists():
        raise ValueError('Runtime snapshot already exists; preserve it or use another work directory')
    fingerprint = solver_fingerprint()
    for path in args.work.glob('*/*/dataset.npz'):
        with np.load(path, allow_pickle=False) as data:
            previous = json.loads(str(data['metadata']))['identity']['code']
            if previous != fingerprint:
                raise ValueError(f'Existing training targets have another runtime: {path}')
    runtime.mkdir(parents=True)
    modules = {}
    for name in ('fkpt2', 'fkpt2_class', 'fkpt2_inference', 'fkpt2_observation',
                 'fkpt2_survey_data', 'fkpt2_emulator', 'fkpt2_cobaya', 'fkpt2_hmc'):
        source = Path(importlib.util.find_spec(name).origin)
        destination = runtime/source.name
        shutil.copyfile(source, destination)
        modules[name] = destination.name
        destination.chmod(0o444)
    hook = ('import sys, importlib.abc, importlib.util\nfrom pathlib import Path\n'
            '_snapshot_root = Path(__file__).resolve().parent\n'
            f'_snapshot_modules = {modules!r}\n'
            'class _SnapshotFinder(importlib.abc.MetaPathFinder):\n'
            '    def find_spec(self, fullname, path=None, target=None):\n'
            '        if fullname in _snapshot_modules:\n'
            '            return importlib.util.spec_from_file_location(fullname, _snapshot_root/_snapshot_modules[fullname])\n'
            'sys.meta_path.insert(0, _SnapshotFinder())\n')
    (runtime/'sitecustomize.py').write_text(hook)
    (runtime/'sitecustomize.py').chmod(0o444)
    atomic_json(runtime/'manifest.json', dict(created_utc=now(), python=sys.version,
        solver_fingerprint=fingerprint, files={p.name:sha256(p) for p in runtime.iterdir() if p.is_file()}))
    print(runtime, flush=True)


def command(args, survey, model, stage, command_line, *, threads=1):
    """Keep output per study and terminate only this controller's child group."""
    log = args.work/f'logs/{stage}-{survey}-{model}.log'
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open('a') as stream:
        stream.write(f'\n# {now()} command: {command_line!r}\n')
        stream.flush()
        child = subprocess.Popen(command_line, cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT,
                                 env=environment(args.work, threads), start_new_session=True)
        state(args.work, survey, model, stage, controller_pid=os.getpid(),
              child_pid=child.pid, command=command_line, log=str(log))
        while child.poll() is None:
            if (args.work/'STOP').exists() or (args.work/f'STOP-{model}').exists():
                os.killpg(child.pid, signal.SIGTERM)
                try:
                    child.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    os.killpg(child.pid, signal.SIGKILL)
                    child.wait()
                raise InterruptedError('Stop requested; completed generation targets and Cobaya checkpoints remain')
            time.sleep(2)
        if child.returncode:
            raise RuntimeError(f'{stage} exited {child.returncode}; inspect {log}')


def preflight(args):
    config = load_config(args.work/f'configs/{args.survey[0]}_{args.model}.json')
    data = args.work/f'data/{args.survey[0]}_pk.npz'
    output = args.work/args.survey[0]/args.model
    reference = np.array([p['ref'] for p in config['parameters'].values()])
    start = time.perf_counter()
    direct = DirectModel(config, data)
    base = direct.predict(reference)
    native_seconds = time.perf_counter()-start
    output.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output/'preflight-base.npz', theta=reference, prediction=base)
    refined = copy.deepcopy(config)
    refined['solver']['Nk'] *= 2
    refined['solver']['nquadSteps'] *= 2
    refined['angular_points'] *= 2
    start = time.perf_counter()
    fine = DirectModel(refined, data).predict(reference)
    refined_seconds = time.perf_counter()-start
    residual = direct.measurement.whitener @ (base-fine)
    chi2 = float(direct.measurement.policy['precision_scale']*(residual @ residual))
    report = dict(identity=identity(config, data), numerical_chi2=chi2,
                  passed=chi2 <= config['validation']['max_numerical_chi2'],
                  timings=dict(native=native_seconds, refined=refined_seconds),
                  scope='Production reference-point refinement, not an emulator/posterior validation')
    np.savez_compressed(output/'preflight.npz', theta=reference, base=base, refined=fine)
    atomic_json(output/'preflight.json', report)
    print(json.dumps(report, indent=2), flush=True)
    if not report['passed']:
        raise SystemExit('Production numerical preflight failed')


def sample(args):
    from mpi4py import MPI
    if MPI.COMM_WORLD.Get_size() != args.ranks:
        raise RuntimeError('Incorrect MPI communicator size')
    from cobaya.mpi import is_main_process, share_mpi
    from cobaya.run import run as run_cobaya
    survey, model = args.survey[0], args.model
    config_path = args.work/f'configs/{survey}_{model}.json'
    config = load_config(config_path)
    data = args.work/f'data/{survey}_pk.npz'
    output = args.work/survey/model
    corrected = args.sampler == 'native-corrected'
    backend = 'delayed' if corrected else 'emulator'
    info = cobaya_info(config_path, data, output, output/f'chains/{backend}',
                       backend='direct' if corrected else 'emulator')
    if corrected:
        from native_recovery import pinned_sampler
        pinned_sampler(args.work)
        options = info['sampler'].pop('mcmc')
        options.update(
            surrogate_config=str(config_path), surrogate_data=str(data),
            surrogate_model=str(output/'model.fkem'), screening_output=str(output/'delayed-screening'),
            subchain_steps=12, direct_fraction=.1, drag=False, temperature=1, oversample_thin=False,
            measure_speeds=False, max_tries='200d')
        info['sampler']['symmetron_native_corrected.NativeCorrectedMCMC'] = options
    labels = dict(hubble='h', omega_b=r'\omega_b', omega_cdm=r'\omega_{\rm cdm}',
                  As=r'A_s', beta0=r'\beta_0', m0=r'm_0\,[h\,{\rm Mpc}^{-1}]',
                  a_ssb=r'a_{\rm ssb}', bias1='b_1', bias2='b_2',
                  eft0=r'\alpha_0', eft2=r'\alpha_2', shot=r'P_{\rm shot}')
    # Broader independent starting distributions; the proposal and posterior
    # priors remain the ones declared by the production configuration.
    for name, specification in config['parameters'].items():
        info['params'][name]['latex'] = labels.get(name, name)
        if specification['target'].startswith('symmetron.'):
            info['params'][name]['ref'] = {'min': specification['min'], 'max': specification['max']}
        else:
            info['params'][name]['ref']['scale'] = max(specification['proposal'],
                                                       .1*(specification['max']-specification['min']))
    info['resume'] = args.resume
    error = None
    if is_main_process():
        try:
            if corrected:
                from native_recovery import record_delayed_run
                record_delayed_run(args.work, survey, model, args.resume,
                                   next(iter(info['sampler'].values())), args.ranks)
            else:
                import_workflow().record_run(config, data, output, 'emulator', args.resume, None)
            atomic_json(output/'production-sampling-info.json', dict(
                ranks=args.ranks, started_utc=now(), sampler=info['sampler'], parameters=info['params'],
                backend=backend, resume=args.resume,
                scope='Dispersed reference distributions, unchanged posterior priors'))
        except Exception as exception:
            error = str(exception)
    error = share_mpi(error)
    if error:
        raise RuntimeError(error)
    _, finished_sampler = run_cobaya(info)
    if corrected:
        finished_sampler._maybe_dump_screening(force=True)


def wait_adopted(args, survey, model, filename, predicate, log_path):
    start = time.monotonic()
    while True:
        path = args.work/survey/model/filename
        if path.exists():
            try:
                if predicate(path):
                    return
            except (OSError, ValueError, KeyError):
                pass
        if log_path.exists() and 'Traceback (most recent call last)' in log_path.read_text()[-12000:]:
            raise RuntimeError(f'Adopted job failed; inspect {log_path}')
        if time.monotonic()-start > 14400:
            raise RuntimeError(f'Adopted job has not completed after four hours: {log_path}')
        if (args.work/'STOP').exists() or (args.work/f'STOP-{model}').exists():
            raise InterruptedError('Stop requested while waiting for the adopted job')
        time.sleep(5)


def run(args):
    from report import compare, study_report
    runner = str(ROOT/'examples/symmetron_emulator_mcmc/run.py')
    this = str(Path(__file__).resolve())
    failures = []
    for survey in args.survey:
        model = args.model
        output = args.work/survey/model
        config_path = args.work/f'configs/{survey}_{model}.json'
        config = load_config(config_path)
        data = args.work/f'data/{survey}_pk.npz'
        try:
            state(args.work, survey, model, 'preflight', controller_pid=os.getpid())
            if args.adopt_preflight and survey == 'cmass':
                wait_adopted(args, survey, model, 'preflight.json', lambda p:True,
                             args.work/f'logs/preflight-{survey}-{model}.log')
            if not (output/'preflight.json').exists():
                command(args, survey, model, 'preflight', [sys.executable, this, 'preflight',
                    '--work', str(args.work), '--survey', survey, '--model', model])
            check = json.loads((output/'preflight.json').read_text())
            if check['identity'] != identity(config, data) or check.get('passed') is not True:
                raise ValueError('Numerical preflight failed or is stale; production configuration requires refinement')
            common = ['--work', str(args.work), '--survey', survey, '--model', model]
            if args.adopt_generation and survey == 'cmass':
                def complete(path):
                    with np.load(path, allow_pickle=False) as dataset:
                        return len(dataset['y']) == len(dataset['X']) == config['training']['samples']
                state(args.work, survey, model, 'generating', controller_pid=os.getpid(),
                      adopted=True, log=str(args.work/f'logs/generate-{survey}-{model}.log'))
                wait_adopted(args, survey, model, 'dataset.npz', complete,
                             args.work/f'logs/generate-{survey}-{model}.log')
            command(args, survey, model, 'generate', [sys.executable, runner, 'generate', *common,
                                                     '--workers', str(args.workers)])
            if args.sampler == 'native-corrected':
                if not (output/'model.fkem').exists():
                    command(args, survey, model, 'train', [sys.executable, runner, 'train', *common],
                            threads=args.training_threads)
                from native_recovery import checked_gate
                if not checked_gate(config, data, output):
                    try:
                        command(args, survey, model, 'validate', [sys.executable, runner, 'validate',
                                                                 *common, '--workers', str(args.workers)])
                    except RuntimeError:
                        if not checked_gate(config, data, output):
                            raise
                state(args.work, survey, model, 'native-correction-required',
                      emulator_passed=json.loads((output/'validation.json').read_text())['passed'],
                      note='The emulator is only a proposal kernel; the posterior target is native')
            for accuracy_attempt in range(0 if args.sampler == 'native-corrected' else 3):
                if not (output/'model.fkem').exists() or accuracy_attempt:
                    command(args, survey, model, 'train', [sys.executable, runner, 'train', *common],
                            threads=args.training_threads)
                try:
                    # Never loosen the numerical, prediction-error or log-L gates.
                    command(args, survey, model, 'validate', [sys.executable, runner, 'validate', *common,
                                                             '--workers', str(args.workers)])
                    break
                except RuntimeError:
                    report_path = output/'validation.json'
                    report = json.loads(report_path.read_text()) if report_path.exists() else {}
                    numerical = report.get('reference_numerical_chi2')
                    if (accuracy_attempt == 2 or numerical is None or
                            numerical > config['validation']['max_numerical_chi2'] or
                            any((output/'chains').glob('emulator.*.txt'))):
                        raise
                    atomic_json(output/f'accuracy-refinement-{accuracy_attempt+1}.json', report)
                    config = load_config(config_path)
                    width = (256, 384)[accuracy_attempt]
                    config['training'].update(layers=[width]*3, whiten_inputs=True,
                                               epochs=max(6000, config['training']['epochs']), patience=500)
                    atomic_json(config_path, config)
                    state(args.work, survey, model, 'refining-emulator',
                          attempt=accuracy_attempt+1, layers=config['training']['layers'],
                          previous_max_emulator_chi2=report.get('max_emulator_chi2'),
                          previous_max_abs_delta_loglike=report.get('max_abs_delta_loglike'))
            diagnostics = None
            backend = 'delayed' if args.sampler == 'native-corrected' else 'emulator'
            for continuation in range(5):
                has_chains = any((output/'chains').glob(f'{backend}.*.txt'))
                sample_command = [args.mpiexec, '-n', str(args.ranks), sys.executable, this, 'sample',
                                  *common, '--ranks', str(args.ranks), '--sampler', args.sampler]
                if has_chains:
                    sample_command.append('--resume')
                command(args, survey, model, 'sample', sample_command)
                diagnostics = study_report(args.work, survey, model, make_plots=True)
                if diagnostics['diagnostics_passed']:
                    break
                # Sampler controls can be tightened without altering the target.
                # Resume checkpoints; never call a finite-length run converged.
                config = load_config(config_path)
                config['mcmc']['Rminus1_stop'] *= .5
                config['mcmc']['Rminus1_cl_stop'] *= .75
                config['mcmc']['max_samples'] *= 2
                atomic_json(config_path, config)
                state(args.work, survey, model, 'extending-chains', continuation=continuation+1,
                      maximum_rank_rhat=diagnostics['maximum_rank_rhat'],
                      minimum_bulk_ess=diagnostics['minimum_bulk_ess'],
                      minimum_tail_ess=diagnostics['minimum_tail_ess'])
            if not diagnostics or not diagnostics['diagnostics_passed']:
                raise RuntimeError('Convergence criteria unmet after five chain segments; inspect convergence.json')
            if args.sampler == 'native-corrected':
                command(args, survey, model, 'native-audit', [sys.executable,
                    str(ROOT/'examples/symmetron_emulator_mcmc/native_recovery.py'),
                    '--work', str(args.work), '--survey', survey, '--model', model,
                    '--samples', str(args.posterior_points), '--workers', str(args.workers)])
            else:
                command(args, survey, model, 'posterior-check', [sys.executable, runner, 'posterior-check',
                    *common, '--samples', str(args.posterior_points), '--workers', str(args.workers)])
                command(args, survey, model, 'analyze', [sys.executable, runner, 'analyze', *common],
                        threads=args.training_threads)
            final = study_report(args.work, survey, model, make_plots=True)
            if not final['ready_for_interpretation']:
                raise RuntimeError('Final convergence/native checks are incomplete')
            state(args.work, survey, model, 'complete', maximum_rank_rhat=final['maximum_rank_rhat'],
                  minimum_bulk_ess=final['minimum_bulk_ess'], minimum_tail_ess=final['minimum_tail_ess'])
            with (args.work/'.comparison.lock').open('w') as lock:
                fcntl.flock(lock, fcntl.LOCK_EX)
                compare(args.work, args.survey, make_plots=True)
        except InterruptedError as error:
            state(args.work, survey, model, 'stopped', error=str(error))
            raise
        except Exception as error:
            failures.append(dict(survey=survey, model=model, error=str(error)))
            state(args.work, survey, model, 'failed', error=str(error))
            print(f'FAILED {survey}/{model}: {error}', flush=True)
    atomic_json(args.work/f'execution-{args.model}.json', dict(finished_utc=now(), failures=failures,
                                                              surveys=args.survey, model=args.model))
    if failures:
        raise SystemExit('Some production studies failed; their gates prevented invalid posterior claims')


def status(args):
    for survey in args.survey:
        for model in ('fast', 'full'):
            path = args.work/f'state/{survey}_{model}.json'
            entry = json.loads(path.read_text()) if path.exists() else dict(stage='queued')
            dataset = args.work/survey/model/'dataset.npz'
            count = None
            if dataset.exists():
                with np.load(dataset, allow_pickle=False) as bundle:
                    count = f"{len(bundle['y'])}/{len(bundle['X'])}"
            print(f"{survey:12s} {model:4s} {entry['stage']:20s} targets={count or '0'}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=['run', 'preflight', 'sample', 'status', 'freeze'])
    parser.add_argument('--work', type=Path, required=True)
    parser.add_argument('--survey', nargs='+', choices=SURVEYS, default=list(SURVEYS))
    parser.add_argument('--model', choices=['fast', 'full'], default='fast')
    parser.add_argument('--workers', type=int, default=6)
    parser.add_argument('--training-threads', type=int, default=2)
    parser.add_argument('--ranks', type=int, default=4)
    parser.add_argument('--mpiexec', default='mpiexec')
    parser.add_argument('--posterior-points', type=int, default=64)
    parser.add_argument('--adopt-preflight', action='store_true')
    parser.add_argument('--adopt-generation', action='store_true')
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--sampler', choices=['emulator', 'native-corrected'], default='emulator',
                        help='Native-corrected uses the trained emulator only to propose states')
    args = parser.parse_args()
    args.work = args.work.resolve()
    if args.workers < 1 or args.ranks < 4 or args.training_threads < 1:
        parser.error('Positive workers/training threads and at least four chains are required')
    if args.stage in ('preflight', 'sample') and len(args.survey) != 1:
        parser.error('This stage requires one survey')
    if args.stage == 'run':
        run(args)
    elif args.stage == 'preflight':
        preflight(args)
    elif args.stage == 'sample':
        sample(args)
    elif args.stage == 'freeze':
        freeze_runtime(args)
    else:
        status(args)


if __name__ == '__main__':
    main()

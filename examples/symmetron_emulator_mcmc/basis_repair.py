"""Supervise repaired training, unchanged accuracy gates and emulator-only MCMC."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time

from basis_joint import SURVEYS
from fkpt2_inference import atomic_json,load_config
from production import ROOT,environment,now,state


def prepare(base,source=None,corpus=None,work=None,runtime=None):
    repair=base/'emulator_repair'
    work=work or repair/'analysis';source=source or repair/'constant-quadrature-inputs'
    corpus=corpus or repair/'smooth';runtime=runtime or repair/'runtime-smooth'
    for name in ('configs','data','logs','state'):(work/name).mkdir(parents=True,exist_ok=True)
    for survey in SURVEYS:
        for name in ('configs/'+survey+'_fast.json','data/'+survey+'_pk.npz'):
            path=work/name
            if not path.exists():shutil.copyfile(source/name,path)
            elif path.read_bytes()!=(source/name).read_bytes():
                raise ValueError('Analysis inputs changed; use a separate analysis directory')
        parent=work/survey;parent.mkdir(exist_ok=True)
        alias=parent/'fast'
        if not alias.exists() and not alias.is_symlink():alias.symlink_to(corpus/survey,target_is_directory=True)
        elif alias.resolve()!=(corpus/survey).resolve():raise ValueError('Analysis points to another target corpus')
    atomic_json(work/'controllers.json',dict(fast=dict(runtime=str(runtime),sampler='emulator')))
    return repair,work,source,corpus,runtime


def run(args):
    repair,work,source,corpus,runtime=prepare(args.base,args.source,args.corpus,args.analysis_work,args.runtime)
    env=environment(args.base,1);env.update(PYTHONPATH=str(runtime),FKPT2_PRODUCTION_RUNTIME=str(runtime))
    script=ROOT/'examples/symmetron_emulator_mcmc'
    status={s:dict(stage='generating',passed=False) for s in SURVEYS}

    def update(survey,stage,**details):
        status[survey].update(stage=stage,**details)
        for root in (args.base,work):
            state(root,survey,'fast',stage,controller_pid=os.getpid(),analysis_work=str(work),**details)
        publish()

    def publish():
        passed=sum(s.get('passed') is True for s in status.values())
        atomic_json(repair/'progress.json',dict(updated_utc=now(),source=str(source),analysis_work=str(work),
            corpus=str(corpus),runtime=str(runtime),
            studies=status,passed_original_and_fresh_gates=passed,total=7,
            requested_sampler='emulator-only',native_fallback=False,
            scope='Original physical priors and accuracy limits unchanged; all seven models must pass before sampling'))
        lines=[f'Fast Symmetron emulator repair — {now()}',f'Both accuracy checks passed: {passed}/7',
               'Sampling: emulator-only; no native correction or fallback.','']
        lines.extend(f"{s:12s} {entry['stage']:24s} {entry.get('detail','')}" for s,entry in status.items())
        (repair/'progress.txt').write_text('\n'.join(lines)+'\n')

    def command(survey,stage,cmd,threads=1,allow_failure=False):
        update(survey,stage)
        log=repair/f'{stage}-{survey}.log'
        local_env=dict(env)
        for name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','VECLIB_MAXIMUM_THREADS','MKL_NUM_THREADS'):
            local_env[name]=str(threads)
        with log.open('a') as stream:
            stream.write(f'\n# {now()} command: {cmd!r}\n');stream.flush()
            child=subprocess.Popen(cmd,cwd=ROOT,stdin=subprocess.DEVNULL,stdout=stream,
                stderr=subprocess.STDOUT,env=local_env,start_new_session=True)
            atomic_json(repair/'active-child.json',dict(pid=child.pid,survey=survey,stage=stage,command=cmd,log=str(log)))
            while child.poll() is None:
                if (repair/'STOP').exists():
                    os.killpg(child.pid,signal.SIGTERM)
                    child.wait(timeout=45)
                    raise InterruptedError('Repair stop requested; checkpoints are preserved')
                time.sleep(2)
        if child.returncode and not allow_failure:raise RuntimeError(f'{stage} failed; inspect {log}')
        return child.returncode

    from basis_model import BasisEmulator
    for survey in SURVEYS:
        try:
            BasisEmulator(source/f'configs/{survey}_fast.json',source/f'data/{survey}_pk.npz',corpus/survey)
        except (OSError,ValueError,KeyError):pass
        else:
            update(survey,'validated',passed=True,detail='Resumed pinned emulator with both native accuracy checks passed')
    publish()
    thresholds=sorted(set([min(args.initial_samples,args.samples),args.samples]))
    for round_index,threshold in enumerate(thresholds):
        if all(s.get('passed') for s in status.values()):break
        while True:
            if (repair/'STOP').exists():
                (corpus/'STOP').write_text('Repair controller stop requested\n')
                raise InterruptedError('Repair stop requested')
            path=corpus/'generation.json'
            generation=json.loads(path.read_text()) if path.exists() else {'studies':{}}
            done=True
            for survey in SURVEYS:
                count=generation['studies'].get(survey,{}).get('completed',0)
                if not status[survey].get('passed'):
                    status[survey].update(stage='generating',detail=f'{count}/{args.samples} native targets; next fit at {threshold}',targets=count)
                    done &= count>=threshold
            publish()
            if done:break
            process=json.loads((repair/'processes.json').read_text())['generation']['pid']
            try:os.kill(process,0)
            except ProcessLookupError:raise RuntimeError('Native target generation stopped before the next fit; resume its checkpoints')
            time.sleep(15)
        for survey in SURVEYS:
            if status[survey].get('passed'):continue
            directory=corpus/survey
            if any((directory/'chains').glob('emulator.*')):
                raise ValueError('Existing sampling artifacts have invalid/stale emulator gates; preserve their provenance')
            command(survey,'training',[sys.executable,str(script/'basis_fit.py'),'--source',str(source),
                '--work',str(corpus),'--survey',survey,'--rows',str(threshold),'--refit-all'],threads=args.training_threads)
            candidate=directory/f'candidate-{threshold}.npz'
            archive=directory/f'previous-models/round-{round_index}'
            for name in ('model.npz','validation.json','validation-fresh.json','validation.npz','validation-fresh.npz'):
                if (directory/name).exists():
                    archive.mkdir(parents=True,exist_ok=True);shutil.copyfile(directory/name,archive/name)
            shutil.copyfile(candidate,directory/'model-new.npz')
            (directory/'model-new.npz').replace(directory/'model.npz')
            result=command(survey,'validating',[sys.executable,str(script/'basis_validate.py'),
                '--source',str(source),'--work',str(corpus),'--survey',survey,
                '--workers',str(args.workers),'--round-index',str(round_index+args.validation_epoch),
                '--native-cache',str(repair/'native-validation-cache')],allow_failure=True)
            checks={name:json.loads((directory/name).read_text()) for name in ('validation.json','validation-fresh.json')}
            if any('max_emulator_chi2' not in c for c in checks.values()):
                raise RuntimeError('Native validation failed before producing accuracy metrics; inspect its log')
            passed=all(c.get('passed') is True for c in checks.values())
            if result and passed:raise RuntimeError('Validation exited unsuccessfully despite passed reports')
            update(survey,'validated' if passed else 'accuracy-failed',passed=passed,
                detail='; '.join(f"{name}: chi2={c.get('max_emulator_chi2')}, |dlogL|={c.get('max_abs_delta_loglike')}" for name,c in checks.items()))
    if not all(s.get('passed') for s in status.values()):
        atomic_json(repair/'result.json',dict(completed=False,stage='accuracy-refinement-required',studies=status,
            note='No emulator-only MCMC was started because at least one original/fresh gate failed'))
        raise RuntimeError('Some repaired emulators require further training; original gates remain enforced')

    from basis_sample import all_gates
    all_gates(work)
    (corpus/'STOP').write_text('All seven original/fresh emulator gates passed; keep trained weights pinned\n')
    from report import study_report,compare
    for survey in SURVEYS:
        config=load_config(work/f'configs/{survey}_fast.json');directory=work/survey/'fast'
        diagnostic=None
        for continuation in range(6):
            cmd=[args.mpiexec,'-n','4',sys.executable,str(script/'basis_sample.py'),'sample',
                 '--work',str(work),'--survey',survey,'--ranks','4',
                 '--max-samples',str(config['mcmc']['max_samples']*2**continuation),
                 '--rminus1-stop',str(config['mcmc']['Rminus1_stop']*.5**continuation)]
            if any((directory/'chains').glob('emulator.*')):cmd.append('--resume')
            command(survey,'sample',cmd)
            diagnostic=study_report(work,survey,'fast',make_plots=True)
            if diagnostic['diagnostics_passed']:break
        if not diagnostic or not diagnostic['diagnostics_passed']:
            raise RuntimeError(f'{survey} has not converged; its diagnostics remain failed')
        command(survey,'posterior-check',[sys.executable,str(script/'basis_sample.py'),'posterior-check',
            '--work',str(work),'--survey',survey,'--samples','64','--workers',str(args.workers)])
        diagnostic=study_report(work,survey,'fast',make_plots=True)
        if not diagnostic['ready_for_interpretation']:raise RuntimeError('Final validation/diagnostics incomplete')
        update(survey,'complete',passed=True,maximum_rank_rhat=diagnostic['maximum_rank_rhat'],
            minimum_bulk_ess=diagnostic['minimum_bulk_ess'],minimum_tail_ess=diagnostic['minimum_tail_ess'])
        with (args.base/'.comparison.lock').open('w') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX);compare(args.base,SURVEYS,make_plots=True)
    atomic_json(args.base/'execution-fast.json',dict(finished_utc=now(),failures=[],surveys=list(SURVEYS),
        model='fast',sampler='emulator-only',analysis_work=str(work)))
    atomic_json(repair/'result.json',dict(completed=True,studies=status))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base',type=Path,required=True)
    parser.add_argument('--samples',type=int,default=8192)
    parser.add_argument('--initial-samples',type=int,default=4096)
    parser.add_argument('--validation-epoch',type=int,default=0)
    parser.add_argument('--source',type=Path)
    parser.add_argument('--corpus',type=Path)
    parser.add_argument('--analysis-work',type=Path)
    parser.add_argument('--runtime',type=Path)
    parser.add_argument('--workers',type=int,default=8)
    parser.add_argument('--training-threads',type=int,default=4)
    parser.add_argument('--mpiexec',default='mpiexec',help='MPI launcher executable or path (default: mpiexec on PATH)')
    args=parser.parse_args();args.base=args.base.resolve()
    if min(args.samples,args.initial_samples)<256 or args.validation_epoch<0:
        parser.error('Use at least256 targets and a nonnegative validation epoch')
    for name in ('source','corpus','analysis_work','runtime'):
        if getattr(args,name) is not None:setattr(args,name,getattr(args,name).resolve())
    with (args.base/'emulator_repair/controller.lock').open('w') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        try:run(args)
        except Exception as error:
            atomic_json(args.base/'emulator_repair/controller-error.json',dict(time=now(),error=str(error)))
            raise


if __name__=='__main__':main()

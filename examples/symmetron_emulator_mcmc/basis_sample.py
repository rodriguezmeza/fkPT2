"""Four-chain emulator-only sampling after unchanged native accuracy checks."""
import argparse
import json
from pathlib import Path

import numpy as np

from basis_joint import SURVEYS
from basis_model import BasisEmulator
from fkpt2_inference import atomic_json, cobaya_info, identity, load_config, predictions, sha256


def paths(work,survey):
    return (work/f'configs/{survey}_fast.json',work/f'data/{survey}_pk.npz',work/survey/'fast')


def all_gates(work):
    cohort={}
    for survey in SURVEYS:
        config,data,output=paths(work,survey)
        emulator=BasisEmulator(config,data,output)
        cohort[survey]=dict(identity=emulator.stamp,model_sha256=emulator.model_sha256)
    return cohort


def study_gate(work,survey):
    """Release an independent study only after its own original/fresh gates.

    The same fingerprinted loader enforces every numerical accuracy limit.
    Other surveys' likelihoods never enter this study's posterior.
    """
    config,data,output=paths(work,survey)
    emulator=BasisEmulator(config,data,output)
    return {survey:dict(identity=emulator.stamp,model_sha256=emulator.model_sha256)}


def run_target(work,survey):
    config,data,output=paths(work,survey)
    emulator=BasisEmulator(config,data,output)
    engine=('reduced-quadratic-native-loop-response' if emulator.arrays.get('operator_emulator',0) else
            'factorized-growth-residual-rbf' if emulator.arrays.get('growth_mean',0) else 'factorized-polynomial-rbf')
    return dict(backend='emulator',engine=engine,
        target_identity=emulator.stamp,model_sha256=emulator.model_sha256,
        math_sha256=emulator.metadata['math_sha256'],
        emulator_loader_sha256=sha256(Path(__file__).with_name('basis_model.py')),
        likelihood_sha256=sha256(Path(__file__).with_name('basis_cobaya.py')),
        posterior_target='emulator',native_calls_in_likelihood=False)


def verify_run(work,survey):
    _,_,output=paths(work,survey)
    expected=run_target(work,survey)
    previous=json.loads((output/'run-emulator.json').read_text())
    if any(previous.get(k)!=v for k,v in expected.items()):
        raise ValueError('Emulator-only chain target, weights or likelihood implementation changed')
    return previous


def sample(work,survey,ranks=4,resume=False,max_samples=None,rminus1=None,independent_study=False):
    from mpi4py import MPI
    if MPI.COMM_WORLD.Get_size()!=ranks or ranks<4:
        raise ValueError('Production emulator sampling requires four communicating MPI chains')
    from cobaya.mpi import is_main_process,share_mpi
    from cobaya.run import run
    config_path,data,output=paths(work,survey)
    config=load_config(config_path)
    info=cobaya_info(config_path,data,output,output/'chains/emulator',max_samples=max_samples)
    info['likelihood']={'basis_cobaya.BasisLikelihood':dict(config_path=str(config_path.resolve()),
        data_path=str(data.resolve()),model_dir=str(output.resolve()),input_params=list(config['parameters']))}
    if rminus1 is not None:info['sampler']['mcmc']['Rminus1_stop']=rminus1
    labels=dict(hubble='h',omega_b=r'\omega_b',omega_cdm=r'\omega_{\rm cdm}',As='A_s',
                beta0=r'\beta_0',m0=r'm_0\,[h\,{\rm Mpc}^{-1}]',a_ssb=r'a_{\rm ssb}',
                bias1='b_1',bias2='b_2',eft0=r'\alpha_0',eft2=r'\alpha_2',shot=r'P_{\rm shot}')
    for name,p in config['parameters'].items():
        info['params'][name]['latex']=labels[name]
        if p['target'].startswith('symmetron.'):
            info['params'][name]['ref']={'min':p['min'],'max':p['max']}
        else:info['params'][name]['ref']['scale']=max(p['proposal'],.1*(p['max']-p['min']))
    info['resume']=resume
    error=None
    if is_main_process():
        try:
            cohort=study_gate(work,survey) if independent_study else all_gates(work)
            target=run_target(work,survey)
            manifest=output/'run-emulator.json'
            existing=any((output/'chains').glob('emulator.*'))
            if existing:
                if not resume:raise ValueError('Existing emulator-only sampling artifacts require --resume')
                verify_run(work,survey)
            elif resume and manifest.exists():verify_run(work,survey)
            atomic_json(manifest,dict(**target,ranks=ranks,cohort=cohort,
                release_scope='independent-study' if independent_study else 'all-seven',
                config=config,scope='Emulator-only Cobaya MCMC; native evaluation is restricted to independent validation/audit commands'))
        except Exception as exception:error=str(exception)
    error=share_mpi(error)
    if error:raise RuntimeError(error)
    # Read model-specific proposal settings only after the gate has passed.
    with np.load(output/'model.npz',allow_pickle=False) as bundle:
        loop_response_model=bool(bundle.get('operator_emulator',0))
    if loop_response_model:
        info['sampler']['mcmc'].update(blocking=[[1,list(config['parameters'])[:7]],
            [4,list(config['parameters'])[7:]]],measure_speeds=False,oversample_thin=False)
    if is_main_process():
        atomic_json(output/'production-sampling-info.json',dict(ranks=ranks,backend='emulator',
            engine=target['engine'],sampler=info['sampler'],parameters=info['params'],resume=resume,
            proposal_implementation_sha256=sha256(Path(__file__).with_name('basis_proposal.py'))))
    from basis_proposal import install
    install()
    run(info)


def posterior_check(work,survey,samples=64,workers=8):
    target=verify_run(work,survey)
    config_path,data,output=paths(work,survey)
    emulator=BasisEmulator(config_path,data,output)
    config=emulator.config;names=list(config['parameters'])
    rows=[]
    for path in sorted((output/'chains').glob('emulator.*.txt')):
        if not path.stem.rsplit('.',1)[-1].isdigit():continue
        with path.open() as stream:header=stream.readline().lstrip('#').split()
        table=np.atleast_2d(np.loadtxt(path));table=table[int(.3*len(table)):]
        rows.append(np.column_stack([table[:,[header.index(n) for n in names]],table[:,header.index('weight')]]))
    if len(rows)<4:raise ValueError('Native posterior check needs all four emulator-only chains')
    table=np.concatenate(rows);weights=table[:,-1]/table[:,-1].sum()
    index=np.random.default_rng(20261129).choice(len(table),samples,p=weights)
    points=table[index,:-1]
    truth=np.array(list(predictions(config,data,points,workers)))
    prediction=emulator.predict(points);measurement=emulator.measurement
    white=(prediction-truth)@measurement.whitener.T
    error=measurement.policy['precision_scale']*np.sum(white*white,axis=1)
    delta=np.array([measurement.logp(p)-measurement.logp(t) for p,t in zip(prediction,truth)])
    limits=config['validation'];passed=bool(error.max()<=limits['max_emulator_chi2'] and abs(delta).max()<=limits['max_abs_delta_loglike'])
    report=dict(passed=passed,identity=target['target_identity'],model_sha256=target['model_sha256'],
        samples=samples,max_emulator_chi2=float(error.max()),max_abs_delta_loglike=float(abs(delta).max()),
        limits=limits,scope='Independent native posterior check after emulator-only sampling; no native corrections were applied to the chains')
    np.savez_compressed(output/'posterior-check-emulator.npz',X=points,truth=truth,prediction=prediction,error_chi2=error,delta_loglike=delta)
    atomic_json(output/'posterior-check-emulator.json',report)
    if not passed:raise RuntimeError('Native posterior check failed; constraints remain unvalidated')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=['sample','posterior-check','check-gates'])
    parser.add_argument('--work',type=Path,required=True)
    parser.add_argument('--survey',choices=SURVEYS)
    parser.add_argument('--ranks',type=int,default=4)
    parser.add_argument('--resume',action='store_true')
    parser.add_argument('--max-samples',type=int)
    parser.add_argument('--rminus1-stop',type=float)
    parser.add_argument('--independent-study',action='store_true',
        help='Release only the selected independent study after its unchanged original/fresh native gates')
    parser.add_argument('--samples',type=int,default=64)
    parser.add_argument('--workers',type=int,default=8)
    args=parser.parse_args();work=args.work.resolve()
    if args.stage=='check-gates':print(json.dumps(all_gates(work),indent=2))
    elif not args.survey:parser.error('--survey is required')
    elif args.stage=='sample':sample(work,args.survey,args.ranks,args.resume,args.max_samples,args.rminus1_stop,args.independent_study)
    else:posterior_check(work,args.survey,args.samples,args.workers)


if __name__=='__main__':main()

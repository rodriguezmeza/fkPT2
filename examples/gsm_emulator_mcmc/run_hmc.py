#!/usr/bin/env python3
"""Run C-gradient HMC/NUTS against a saved observed-vector hybrid emulator.

The smooth neural density supplies reversible proposals. An endpoint MH
correction retains the original hybrid's CLASS/GSM fallback and full priors.
Use sample_saved.py for the matched direct and hybrid Metropolis references.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import copy
import hashlib
import json
import multiprocessing
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

import numpy as np

import run as example
from sample_saved import digest, initial_states, write_json
from fkpt2_hmc import BoundedCoordinates, EmulatorDensity, GradientEmulator, sample
from fkpt2_survey_data import SurveyData

PROJECT=Path(__file__).resolve().parents[2]


def coordinate_system(configuration):
    c=configuration['coordinates']
    return BoundedCoordinates(c['names'],c['bounds'],c['transforms'],c['mean'],c['factor'])


def initialize(configuration):
    """Each worker owns its C models and native CLASS/GSM workspace."""
    global DENSITY, COORDINATES, ENDPOINT, SETTINGS
    SETTINGS=configuration
    config=configuration['analysis'];paths=configuration['paths']
    sys.path.insert(0,paths['module_dir'])
    survey=SurveyData(config['survey_data']);COORDINATES=coordinate_system(configuration)
    raw=GradientEmulator(paths['model'],paths['gradient_library'])
    DENSITY=EmulatorDensity(raw,survey.data,survey.covariance,survey.likelihood,
                           config.get('priors'),COORDINATES)
    example.initialize_worker(paths['module_dir'],configuration['target'],config['design'],paths['model'],
        survey.data,survey.covariance,config['observation_operator'],config['survey_data']['likelihood'],
        config.get('priors'),config.get('inference_parameters'),True,config.get('emulator_trust_region'))
    ENDPOINT=example._WORKER_LIKELIHOOD


def endpoint(position):
    theta,jac,_,_=COORDINATES.decode_with_jacobian(position)
    return ENDPOINT(theta)+jac


def worker(task):
    index,method,physical_initial,filename,fingerprint=task
    path=Path(filename)
    if path.exists():
        with np.load(path,allow_pickle=False) as data:
            if str(data['fingerprint'])!=fingerprint:raise ValueError('Existing chain has different inputs')
        return str(path)
    options=SETTINGS['sampling'];started=time.perf_counter();endpoint_calls=0
    native_before=ENDPOINT.evaluations;gradient_before=DENSITY.gradient_calls
    native_trace=[];endpoint_trace=[];gradient_trace=[];warmup_seconds=0.
    def target(z):
        nonlocal endpoint_calls
        endpoint_calls+=1
        return endpoint(z)
    def progress(done,total):
        nonlocal warmup_seconds
        native_trace.append(ENDPOINT.evaluations-native_before)
        endpoint_trace.append(endpoint_calls);gradient_trace.append(DENSITY.gradient_calls-gradient_before)
        if done==options['warmup']:warmup_seconds=time.perf_counter()-started
        if done%250==0 or done==total:
            print(f'{method} chain {index+1}: {done}/{total}, '
                  f'{time.perf_counter()-started:.1f}s, native={ENDPOINT.evaluations}',flush=True)
    seed=[options['seed'],0x48414d49,1 if method=='hmc' else 2,index+1]
    position=COORDINATES.encode(physical_initial)
    latent,probability,records=sample(DENSITY,position,draws=options['draws'],warmup=options['warmup'],
        seed=seed,method=method,target=target,target_accept=options['target_accept'],
        trajectory_length=options['trajectory_length'],max_depth=options['max_depth'],progress=progress)
    chain=np.array([COORDINATES.decode(z) for z in latent])
    jac=np.array([COORDINATES.decode_with_jacobian(z)[1] for z in latent])
    details={key:np.array([r[key] for r in records]) for key in records[0]}
    temporary=path.with_suffix('.tmp.npz')
    np.savez_compressed(temporary,chain=chain,log_probability=probability-jac,position=latent,
        burn=options['warmup'],parameter_names=COORDINATES.names,initial=physical_initial,
        solver_evaluations=ENDPOINT.evaluations-native_before,endpoint_calls=endpoint_calls,
        gradient_calls=DENSITY.gradient_calls-gradient_before,elapsed_seconds=time.perf_counter()-started,
        warmup_seconds=warmup_seconds,native_calls_cumulative=native_trace,
        endpoint_calls_cumulative=endpoint_trace,gradient_calls_cumulative=gradient_trace,
        fingerprint=fingerprint,**details)
    temporary.replace(path)
    return str(path)


def validate(configuration,reference):
    """Parity with the frozen native forward evaluator and full-density FD."""
    initialize(configuration)
    import fkpt2
    from fkpt2_observation import ObservedLikelihood
    raw=fkpt2.Emulator(configuration['paths']['model'])
    config=configuration['analysis'];survey=SurveyData(config['survey_data'])
    check=ObservedLikelihood(raw,survey.data,survey.covariance,config['survey_data']['likelihood'],config.get('priors'))
    rng=np.random.default_rng(82317)
    points=reference[rng.choice(len(reference),64,replace=False)]
    # Test both sides of the trust boundary as well as posterior and prior tails.
    bounds=COORDINATES.bounds
    points=np.vstack([points,bounds[:,0]+rng.uniform(.02,.98,(16,len(bounds)))*np.diff(bounds).ravel()])
    parity=[];scores=[];gradient_error=[]
    started=time.perf_counter()
    for theta in points:
        p=DENSITY.model.predict(theta);r=raw.predict(theta)
        parity.append(float(np.max(np.abs(p-r))))
        scores.append(abs(DENSITY.physical(theta)-check(theta)))
        z=COORDINATES.encode(theta);_,gradient=DENSITY(z)
        numerical=[]
        for j in range(len(z)):
            step=2e-5*max(1.,abs(z[j]));delta=np.zeros(len(z));delta[j]=step
            numerical.append((DENSITY(z+delta)[0]-DENSITY(z-delta)[0])/(2*step))
        error=np.abs(gradient-numerical)/np.maximum(1.,np.abs(gradient))
        gradient_error.append(float(np.max(error)))
    report={'points':len(points),'posterior_points':64,'full_prior_tail_points':16,
        'maximum_forward_absolute_difference':max(parity),'maximum_physical_logp_absolute_difference':max(scores),
        'maximum_gradient_scaled_error':max(gradient_error),
        'gradient_error_definition':'max(abs(analytic-central_difference)/max(1,abs(analytic)))',
        'finite_difference_step':'2e-5*max(1,abs(whitened_logit_coordinate))',
        'seconds':time.perf_counter()-started}
    if max(parity)>1e-11 or max(scores)>1e-7 or max(gradient_error)>2e-4:
        raise ValueError(f'Actual-model gradient/parity validation failed: {report}')
    return report


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--baseline',type=Path,default=PROJECT/'work/boss_dr12/cmass_ngc_whitened')
    p.add_argument('--output',type=Path,default=PROJECT/'work/boss_dr12/cmass_hamiltonian')
    p.add_argument('--metric-chain',type=Path)
    p.add_argument('--module-dir',type=Path)
    p.add_argument('--gradient-library',type=Path)
    p.add_argument('--chains',type=int,default=8);p.add_argument('--workers',type=int,default=8)
    p.add_argument('--draws',type=int,default=6000);p.add_argument('--warmup',type=int,default=1500)
    p.add_argument('--seed',type=int,default=20261129)
    p.add_argument('--target-accept',type=float,default=.85)
    p.add_argument('--trajectory-length',type=float,default=2.)
    p.add_argument('--max-depth',type=int,default=9)
    p.add_argument('--target',choices=['emulator','direct'],default='emulator',
                   help='emulator is the original hybrid, including native fallback')
    p.add_argument('--methods',nargs='+',choices=['hmc','nuts'],default=['hmc','nuts'])
    p.add_argument('--validate-only',action='store_true')
    a=p.parse_args();started=time.perf_counter()
    if not (a.chains>=2 and 1<=a.workers<=a.chains and a.draws>=8 and a.warmup>=1 and
            .5<a.target_accept<1 and a.trajectory_length>0 and 1<=a.max_depth<=12):
        p.error('Invalid chains/workers/draws/warmup or Hamiltonian settings')
    baseline=a.baseline.resolve();output=a.output.resolve()
    if baseline==output:p.error('Preserve the baseline directory')
    base=json.loads((baseline/'summary.json').read_text());config=copy.deepcopy(base['configuration'])
    if not config.get('emulate_observed'):p.error('This example needs an observed-vector emulator')
    output.mkdir(parents=True,exist_ok=True);(output/'checkpoints').mkdir(exist_ok=True)
    module_dir=(a.module_dir or Path(base['provenance']['solver_binary']).parent).resolve()
    sys.path.insert(0,str(module_dir));import fkpt2
    if digest(fkpt2.__file__)!=base['provenance']['solver_sha256']:raise ValueError('Frozen native solver differs')
    # This is inference from frozen weights, with no training/export calls.
    # Verify the executed likelihood sources; record training-helper versions
    # separately rather than treating a training-only edit as a target change.
    for filename,key in [('fkpt2_observation.py','observation_code_sha256'),
                         ('fkpt2_survey_data.py','survey_data_code_sha256')]:
        if digest(PROJECT/'python'/filename)!=base['provenance'][key]:raise ValueError('Baseline likelihood source differs')
    expected=json.loads((baseline/'artifact_sha256.json').read_text())['gsm.fkem']
    if digest(baseline/'gsm.fkem')!=expected or digest(baseline/'survey_input.npz')!=base['survey_data']['sha256']:
        raise ValueError('Frozen model/data differ')
    build_started=time.perf_counter()
    library=a.gradient_library.resolve() if a.gradient_library else output/'libfkpt2_emulator.dylib'
    command=[os.environ.get('CC','cc'),'-O3','-std=c11','-fPIC','-shared','-I'+str(PROJECT/'include'),
             str(PROJECT/'addons/emulator/emulator.c'),'-lm','-o',str(library)]
    if not a.gradient_library and not library.exists():subprocess.run(command,check=True)
    build_seconds=time.perf_counter()-build_started
    metric=(a.metric_chain or baseline/'direct_chain.npz').resolve()
    with np.load(metric,allow_pickle=False) as d:
        if d['parameter_names'].tolist()!=base['parameter_names']:raise ValueError('Metric parameter order differs')
        reference=d['chain'][:,int(d['burn']):].reshape((-1,len(base['parameter_names'])))
    bounds=np.asarray(list(config.get('inference_parameters',config['design']['parameters']).values()))
    coordinates=BoundedCoordinates.from_samples(base['parameter_names'],bounds,base['sampler']['transforms'],reference)
    for name in ['gsm.fkem','gsm.json','survey_input.npz']:
        if not (output/name).exists():shutil.copy2(baseline/name,output/name)
        if digest(output/name)!=digest(baseline/name):raise ValueError('Copied baseline artifact differs')
    config['survey_data']['path']=str(output/'survey_input.npz')
    settings={'analysis':config,'target':a.target,
        'coordinates':{'names':list(coordinates.names),'bounds':bounds.tolist(),'transforms':coordinates.transforms,
                       'mean':coordinates.mean.tolist(),'factor':coordinates.factor.tolist()},
        'sampling':{'chains':a.chains,'workers':a.workers,'draws':a.draws,'warmup':a.warmup,'seed':a.seed,
                    'target_accept':a.target_accept,'trajectory_length':a.trajectory_length,'max_depth':a.max_depth,
                    'initial':initial_states(base,a.chains,a.seed).tolist()},
        'paths':{'module_dir':str(module_dir),'model':str(output/'gsm.fkem'),'gradient_library':str(library)},
        'provenance':{'native_sha256':digest(fkpt2.__file__),'model_sha256':expected,
                      'survey_sha256':digest(output/'survey_input.npz'),'gradient_library_sha256':digest(library),
                      'metric_chain':str(metric),'metric_chain_sha256':digest(metric),
                      'metric_scope':'Fixed full-logit covariance from an archived direct posterior; reused before warmup',
                      'gradient_source_sha256':digest(PROJECT/'addons/emulator/emulator.c'),
                      'sampler_source_sha256':digest(PROJECT/'python/fkpt2_hmc.py'),
                      'observation_source_sha256':digest(PROJECT/'python/fkpt2_observation.py'),
                      'survey_source_sha256':digest(PROJECT/'python/fkpt2_survey_data.py'),
                      'training_helper_current_sha256':digest(PROJECT/'python/fkpt2_emulator.py'),
                      'training_helper_baseline_sha256':base['provenance']['emulator_workflow_sha256'],
                      'training_helper_scope':'No training or model export is executed; weights are independently hashed',
                      'driver_sha256':digest(__file__),
                      'random_streams':'SeedSequence([seed, 0x48414d49, hmc=1/nuts=2, chain+1])'}}
    identity=output/'run_identity.json'
    if identity.exists() and json.loads(identity.read_text())!=settings:raise ValueError('Existing run configuration differs')
    write_json(identity,settings)
    fingerprint=hashlib.sha256(json.dumps(settings,sort_keys=True).encode()).hexdigest()
    snapshot=output/'source_snapshots';snapshot.mkdir(exist_ok=True)
    for source in [Path(__file__),PROJECT/'python/fkpt2_hmc.py',PROJECT/'addons/emulator/emulator.c',
                   PROJECT/'include/fkpt2_emulator.h',Path(example.__file__),
                   PROJECT/'python/fkpt2_emulator.py',PROJECT/'python/fkpt2_observation.py',
                   PROJECT/'python/fkpt2_survey_data.py']:
        destination=snapshot/source.name
        if destination.exists() and digest(source)!=digest(destination):raise ValueError('Executed source differs from snapshot')
        shutil.copy2(source,destination)
    validation_path=output/'gradient_validation.json'
    if not validation_path.exists():write_json(validation_path,validate(settings,reference))
    setup_seconds=time.perf_counter()-started
    if a.validate_only:
        print(validation_path.read_text());return
    timing_path=output/'sampling_times.json'
    timing=json.loads(timing_path.read_text()) if timing_path.exists() else {}
    for method in a.methods:
        if (output/f'{method}_chain.npz').exists():continue
        if method in timing:raise ValueError('Incomplete earlier timing; preserve/audit before resuming into a new output')
        tasks=[(i,method,point,str(output/f'checkpoints/{method}_chain{i}.npz'),fingerprint)
               for i,point in enumerate(settings['sampling']['initial'])]
        print(f'Starting {method}: {a.chains} x ({a.warmup} warmup + {a.draws} retained)',flush=True)
        t=time.perf_counter();complete=False
        timing[method]={'running':True};write_json(timing_path,timing)
        try:
            with ProcessPoolExecutor(max_workers=a.workers,mp_context=multiprocessing.get_context('spawn'),
                initializer=initialize,initargs=(settings,)) as pool:paths=list(pool.map(worker,tasks))
            complete=True
        finally:
            timing[method]={'seconds':time.perf_counter()-t,'completed':complete,'running':False}
            write_json(timing_path,timing)
        chains=[];probabilities=[];diagnostics={};calls=gradients=endpoints=0
        for filename in paths:
            with np.load(filename,allow_pickle=False) as d:
                chains.append(d['chain']);probabilities.append(d['log_probability'])
                calls+=int(d['solver_evaluations']);gradients+=int(d['gradient_calls']);endpoints+=int(d['endpoint_calls'])
                for key in ['accept_stat','leapfrogs','depth','divergent','energy_error','energy','max_depth',
                            'outer_accept','outer_accept_probability','correction_attempted','step_size','warmup',
                            'native_calls_cumulative','endpoint_calls_cumulative','gradient_calls_cumulative']:
                    diagnostics.setdefault(key,[]).append(d[key])
        np.savez_compressed(output/f'{method}_chain.npz',chain=np.array(chains),log_probability=np.array(probabilities),
            burn=a.warmup,parameter_names=base['parameter_names'],elapsed_seconds=timing[method]['seconds'],
            solver_evaluations=calls,gradient_calls=gradients,endpoint_calls=endpoints,**diagnostics)
        print(f'Finished {method}: {timing[method]["seconds"]:.3f}s, {calls} native calls, {gradients} gradients',flush=True)
    write_json(output/'setup.json',{'seconds':setup_seconds,'gradient_build_seconds':build_seconds,
        'gradient_build_command':command,'model_training_seconds_this_run':0.,
        'model_preparation_seconds_reused':base['runtime']['preparation_seconds'],
        'historical_posterior_acquisition_seconds':base['runtime'].get('historical_posterior_dependency_seconds',
            base['runtime'].get('posterior_source_mcmc_seconds',0.)+base['runtime'].get('posterior_source_preparation_seconds',0.)),
        'scope':'Sampling timers include worker startup, warmup and production; setup and archived training/metric acquisition separate'})


if __name__=='__main__':main()

#!/usr/bin/env python3
"""Run longer independent CMASS chains using a verified saved model/proposal.

Training is reused. Each chain checkpoints its exact sampler/RNG state, so an
interrupted run can be resumed by repeating the command. The baseline results
are preserved. Both methods use equal process counts and run sequentially.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import copy
import csv
import hashlib
import json
import multiprocessing
import os
from pathlib import Path
import shutil
import sys
import time

import numpy as np

import run as example

PROJECT = Path(__file__).resolve().parents[2]


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, value):
    path = Path(path)
    temporary = path.with_suffix('.tmp.json')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False)+'\n')
    temporary.replace(path)


def chain_worker(task):
    index, initial, proposal, steps, seed, method, checkpoint_size, filename, transforms, fingerprint = task
    path = Path(filename)
    coordinates = example.SamplerCoordinates(list(transforms['names']), transforms['transforms'])
    position = coordinates.encode(np.asarray(initial))[None,:]
    state = None
    arrays, probabilities = [], []
    accepted, evaluations, completed, previous_seconds = 0, 0, 0, 0.
    if path.exists():
        with np.load(path, allow_pickle=False) as d:
            if str(d['fingerprint']) != fingerprint:
                raise ValueError(f'Checkpoint configuration differs: {path}')
            arrays, probabilities = [d['chain']], [d['log_probability']]
            completed, accepted = len(arrays[0]), int(d['accepted'])
            evaluations, previous_seconds = int(d['solver_evaluations']), float(d['elapsed_seconds'])
            position = d['sampler_position'][None,:]
            state = {'rng_state':json.loads(str(d['rng_state'])),
                     'log_probability':d['sampler_log_probability'].reshape(1)}
    if completed > steps:
        raise ValueError('Checkpoint has more steps than requested')
    before = getattr(example._WORKER_LIKELIHOOD, 'evaluations', 0)
    started = time.perf_counter()
    while completed < steps:
        count = min(checkpoint_size, steps-completed)
        def progress(step, elapsed):
            if step % 500 == 0 or step == count:
                print(f'  {method} chain {index+1}: {completed+step}/{steps}, '
                      f'{previous_seconds+time.perf_counter()-started:.1f}s', flush=True)
        draw, logp, _, final = example.metropolis(example._WORKER_LIKELIHOOD, position, proposal,
            steps=count, seed=seed, progress=progress, return_state=True,
            rng_state=state['rng_state'] if state else None,
            initial_log_probability=state['log_probability'] if state else None)
        physical_logp = logp[0].copy()
        if coordinates.transforms:
            physical_logp -= np.sum(draw[0,:,[j for j,_ in coordinates.transforms]],axis=0)
        arrays.append(coordinates.decode(draw[0])); probabilities.append(physical_logp)
        completed += count; accepted += int(final['accepted'][0])
        position, state = final['position'], final
        chain, probability = np.concatenate(arrays), np.concatenate(probabilities)
        temporary = path.with_suffix('.tmp.npz')
        np.savez_compressed(temporary, chain=chain, log_probability=probability, accepted=accepted,
            solver_evaluations=evaluations+getattr(example._WORKER_LIKELIHOOD,'evaluations',0)-before,
            elapsed_seconds=previous_seconds+time.perf_counter()-started,
            sampler_position=position[0], sampler_log_probability=final['log_probability'][0],
            rng_state=json.dumps(final['rng_state']), fingerprint=fingerprint)
        temporary.replace(path)
        arrays, probabilities = [chain], [probability]
    return str(path)


def initial_states(base, chains, seed):
    names = base['parameter_names']
    bounds = np.asarray(list(base['configuration'].get('inference_parameters',
                           base['configuration']['design']['parameters']).values()))
    coordinates = example.SamplerCoordinates(names,base['sampler'].get('transforms'))
    original = np.asarray(base['sampler']['shared_initial_states'])
    points = list(original[:chains].copy())
    factor = np.linalg.cholesky(np.asarray(base['sampler']['shared_proposal']))
    rng = np.random.default_rng([seed,0x434d4153,99])
    for _ in range(100000):
        if len(points) == chains: return np.asarray(points)
        center = coordinates.encode(original[len(points)%len(original)])
        point = coordinates.decode(center+.15*factor@rng.normal(size=len(names)))
        if example.within_bounds(point,bounds): points.append(point)
    raise ValueError('Cannot initialize the requested chains inside the prior box')


def summarize(output, base, config, timing, setup_seconds, module_dir):
    import fkpt2
    from fkpt2_observation import SurveyObservation, ObservedModel, ObservedLikelihood, HybridModel
    from fkpt2_survey_data import SurveyData
    names = base['parameter_names']; options = config['mcmc']
    report = copy.deepcopy(base)
    report['configuration'] = config
    report['posterior'], report['sampler']['evaluations'] = {}, {}
    draws = {}
    for method in ('direct','emulator'):
        with np.load(output/f'{method}_chain.npz',allow_pickle=False) as d:
            draws[method] = d['chain']
            report['posterior'][method] = example.summarize(d['chain'],options['burn'],names)
            calls = int(d['solver_evaluations'])
            report['sampler']['evaluations'][method] = {'likelihood_calls':options['chains']*(options['steps']+1),
                'direct_solver_evaluations':calls, 'CLASS_evaluations':calls,
                'acceptance':d['acceptance'].tolist()}
    report['sampler'].update(workers_per_method=options['workers'],shared_initial_states=options['initial'],
        common_random_numbers=False, random_streams='Independent SeedSequence namespace for each method and chain',
        proposal_calibration={'scope':'Frozen from the baseline; no adaptation or recalibration'},
        checkpoint_steps=options['checkpoint_steps'])
    report['comparison'] = {}
    for name in names:
        a,b = [report['posterior'][m][name] for m in ('direct','emulator')]
        report['comparison'][name] = {'median_shift_in_direct_sigma':(b['median']-a['median'])/a['std'],
            'interval_width_ratio':(b['q84']-b['q16'])/(a['q84']-a['q16']),
            'mean_difference':b['mean']-a['mean'],
            'combined_mean_mcse':float(np.hypot(a['mean_mcse'],b['mean_mcse']))}
    design = dict(config['design'],parameters=config.get('inference_parameters',config['design']['parameters']))
    survey = SurveyData(config['survey_data']); operator = SurveyObservation(design,config['observation_operator'])
    survey.validate_operator(operator)
    direct = ObservedModel(example.DirectGSM(design),operator)
    raw = fkpt2.Emulator(output/'gsm.fkem')
    model = raw if config.get('emulate_observed') else ObservedModel(raw,operator)
    if config.get('inference_parameters') is not None:
        model = HybridModel(model,direct,np.asarray(list(design['parameters'].values())),config.get('emulator_trust_region'))
    likelihoods = [ObservedLikelihood(m,survey.data,survey.covariance,config['survey_data']['likelihood'],
                                      config.get('priors')) for m in (direct,model)]
    retained = draws['direct'][:,options['burn']:].reshape((-1,len(names)))
    rng = np.random.default_rng([options['seed'],0x434d4153,100])
    n = config['benchmark']['direct_evaluations']
    points = retained[rng.integers(len(retained),size=n)]
    direct_timing, direct_logp = example.benchmark(likelihoods[0],points)
    emulator_timing,_ = example.benchmark(likelihoods[1],points[np.arange(config['benchmark']['emulator_evaluations'])%n])
    np.savez_compressed(output/'likelihood_comparison.npz',theta=points,direct_logp=direct_logp,
                        emulator_logp=np.array([likelihoods[1](p) for p in points]))
    runtime = report['runtime']
    preparation = base['runtime']['preparation_seconds']+setup_seconds
    runtime.update(direct_mcmc_seconds=timing['direct']['seconds'],emulator_mcmc_seconds=timing['emulator']['seconds'],
        preparation_seconds=preparation, saved_model_setup_seconds=setup_seconds,
        preparation_scope=base['runtime'].get('preparation_scope', 'Measured preparation')+'; charged once plus saved-model setup',
        current_generation_seconds=0.,current_training_seconds=0.,
        direct_likelihood=direct_timing,emulator_likelihood=emulator_timing,
        likelihood_speedup=direct_timing['median_seconds']/emulator_timing['median_seconds'],
        mcmc_speedup=timing['direct']['seconds']/timing['emulator']['seconds'],
        one_fit_speedup_including_preparation=timing['direct']['seconds']/(preparation+timing['emulator']['seconds']),
        complete_example_seconds=None)
    if 'posterior_source_mcmc_seconds' in base['runtime']:
        historical_fields = ['pilot_seconds', 'operator_setup_seconds', 'operator_validation_seconds',
                             'model_load_seconds', 'proposal_calibration_seconds']
        runtime['historical_reference_cost_fields'] = {k:runtime.pop(k) for k in historical_fields if k in runtime}
        historical = (base['runtime']['posterior_source_mcmc_seconds']+
                      base['runtime'].get('posterior_source_preparation_seconds', 0.))
        runtime['historical_posterior_dependency_seconds'] = historical
        runtime['one_fit_speedup_including_posterior_acquisition'] = timing['direct']['seconds'] / (
            historical+preparation+timing['emulator']['seconds'])
        runtime['posterior_available_speedup_including_preparation'] = runtime['one_fit_speedup_including_preparation']
    for stale in ['preparation_break_even_likelihood_evaluations','break_even_mcmc_fits_at_this_parallelism']:
        runtime.pop(stale,None)
    runtime['baseline_sampling_seconds'] = {m:base['runtime'][f'{m}_mcmc_seconds'] for m in ('direct','emulator')}
    report['provenance'].update(example_sha256=digest(Path(example.__file__)),
        sampling_driver_sha256=digest(__file__),sampling_driver='sample_saved.py',
        baseline_example_sha256=base['provenance']['example_sha256'],solver_binary=fkpt2.__file__,
        training_helper_current_sha256=digest(PROJECT/'python/fkpt2_emulator.py'),
        training_helper_baseline_sha256=base['provenance']['emulator_workflow_sha256'],
        training_helper_scope='Saved-weight inference; no training/export functions are executed')
    report['survey_data'] = survey.describe()
    report['scope'] = ('Measured '+survey.metadata.get('label', 'survey')+
        '; fresh independent direct CLASS/GSM and hybrid chains with identical data, covariance, priors and observation operator. '+
        config.get('analysis_scope', ''))
    report['checks'].update(
        all_split_rhat_below_1_05=all(v['split_rhat'] is not None and v['split_rhat']<1.05 for p in report['posterior'].values() for v in p.values()),
        all_ess_above_100=all(v['ess']>100 for p in report['posterior'].values() for v in p.values()),
        all_median_shifts_below_0_1_sigma=all(abs(v['median_shift_in_direct_sigma'])<.1 for v in report['comparison'].values()))
    predictions = {label:mod.predict([report['posterior'][method][n]['median'] for n in names])
        for label,mod,method in [('Direct GSM',direct,'direct'),('C emulator',model,'emulator')]}
    np.savez_compressed(output/'posterior_predictions.npz',s=survey.s,ells=survey.ells,
                        direct=predictions['Direct GSM'],emulator=predictions['C emulator'])
    observation = dict(s=survey.s,ells=survey.ells,data=survey.data,covariance=survey.covariance)
    example.plots(output,draws['direct'],draws['emulator'],report,observation,predictions)
    write_json(output/'summary.json',report)
    with (output/'parameter_comparison.csv').open('w',newline='') as f:
        writer = csv.writer(f);writer.writerow(['parameter','method','median','q16','q84','std','split_rhat','ess','mean_mcse'])
        for name in names:
            for method in ('direct','emulator'):
                v=report['posterior'][method][name]
                writer.writerow([name,method,*[v[k] for k in ['median','q16','q84','std','split_rhat','ess','mean_mcse']]])
    lines=['Long CMASS chains: saved model and frozen proposal',
           f'{options["chains"]} chains x {options["steps"]} steps; burn={options["burn"]}; workers={options["workers"]}']
    for name in names:
        lines.append(name+': '+ ' | '.join(f'{m}: {report["posterior"][m][name]["median"]:.7g} '
          f'[{report["posterior"][m][name]["q16"]:.7g}, {report["posterior"][m][name]["q84"]:.7g}]' for m in ('direct','emulator')))
    lines += [f'Direct MCMC: {runtime["direct_mcmc_seconds"]:.3f} s',f'Emulator MCMC: {runtime["emulator_mcmc_seconds"]:.3f} s',
              f'Sampling speedup: {runtime["mcmc_speedup"]:.3f}x',
              f'Speedup including original preparation: {runtime["one_fit_speedup_including_preparation"]:.3f}x']
    (output/'summary.txt').write_text('\n'.join(lines)+'\n');print('\n'.join(lines),flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--baseline',type=Path,default=PROJECT/'work/boss_dr12/cmass_ngc_final')
    p.add_argument('--output',type=Path,default=PROJECT/'work/boss_dr12/cmass_ngc_long')
    p.add_argument('--module-dir',type=Path)
    p.add_argument('--chains',type=int,default=8);p.add_argument('--workers',type=int,default=8)
    p.add_argument('--steps',type=int,default=12800);p.add_argument('--burn',type=int,default=2000)
    p.add_argument('--checkpoint-steps',type=int,default=1000);p.add_argument('--seed',type=int,default=20261126)
    p.add_argument('--methods',nargs='+',choices=['direct','emulator'],default=['direct','emulator'])
    a=p.parse_args();started=time.perf_counter()
    if not 2<=a.chains or not 1<=a.workers<=a.chains or not 0<=a.burn<a.steps-7 or a.checkpoint_steps<1:
        p.error('Use >=2 chains, valid workers, >=8 retained draws and positive checkpoint size')
    baseline,output=a.baseline.resolve(),a.output.resolve()
    if baseline==output: p.error('Output must preserve the baseline directory')
    base=json.loads((baseline/'summary.json').read_text())
    module_dir=(a.module_dir or Path(base['provenance']['solver_binary']).parent).resolve()
    sys.path.insert(0,str(module_dir));import fkpt2
    if digest(fkpt2.__file__)!=base['provenance']['solver_sha256']:
        raise ValueError('Native solver binary differs from baseline')
    for filename,key in [('fkpt2_observation.py','observation_code_sha256'),('fkpt2_survey_data.py','survey_data_code_sha256')]:
        if digest(PROJECT/'python'/filename)!=base['provenance'][key]:
            raise ValueError(f'Model/likelihood source differs from baseline: {filename}')
    if digest(baseline/'survey_input.npz')!=base['survey_data']['sha256']:
        raise ValueError('Baseline measurement bundle changed')
    expected_model=json.loads((baseline/'artifact_sha256.json').read_text())['gsm.fkem']
    if digest(baseline/'gsm.fkem')!=expected_model:raise ValueError('Baseline trained model changed')
    config=copy.deepcopy(base['configuration'])
    config['mcmc'].update(chains=a.chains,workers=a.workers,steps=a.steps,burn=a.burn,seed=a.seed,
        initial=initial_states(base,a.chains,a.seed).tolist(),proposal=base['sampler']['shared_proposal'],
        checkpoint_steps=a.checkpoint_steps)
    config['mcmc'].pop('calibration',None)
    config['survey_data']['path']=str(output/'survey_input.npz')
    identity={'configuration':config,'solver_sha256':digest(fkpt2.__file__),'model_sha256':expected_model,
              'input_sha256':base['survey_data']['sha256'],
              'random_streams':'SeedSequence([seed, 0x434d4153, method+1, chain+1])'}
    fingerprint=hashlib.sha256(json.dumps(identity,sort_keys=True).encode()).hexdigest()
    output.mkdir(parents=True,exist_ok=True);(output/'checkpoints').mkdir(exist_ok=True)
    if (output/'run_identity.json').exists():
        if json.loads((output/'run_identity.json').read_text())!=identity:
            raise ValueError('Output contains a different run configuration')
    else:
        write_json(output/'run_identity.json',identity)
        for name in ['gsm.fkem','gsm.json','survey_input.npz','pre_sampling_validation.json','observation.npz','observation_operator.npz','observation_stages.npz']:
            if (baseline/name).exists():shutil.copy2(baseline/name,output/name)
        write_json(output/'baseline_summary.json',base)
        write_json(output/'configuration.json',config)
    for destination,source in [(output/'sampling_source.py',Path(__file__)),
                               (output/'run_source.py',Path(example.__file__))]:
        if destination.exists() and digest(destination)!=digest(source):
            raise ValueError('Existing executed source differs; preserve these results and use a new output directory')
        if not destination.exists():shutil.copy2(source,destination)
    os.environ['OMP_NUM_THREADS']=str(config.get('class_threads',4))
    os.environ.setdefault('MPLCONFIGDIR',str(output/'.matplotlib'))
    from fkpt2_survey_data import SurveyData
    survey=SurveyData(config['survey_data'])
    if survey.sha256!=base['survey_data']['sha256']:raise ValueError('Copied data differs')
    timing_path=output/'sampling_times.json'
    timing=json.loads(timing_path.read_text()) if timing_path.exists() else {}
    setup_seconds=time.perf_counter()-started
    for method in a.methods:
        if (output/f'{method}_chain.npz').exists():continue
        record=timing.setdefault(method,{'seconds':0.,'attempts':[]})
        if record.get('running'):raise ValueError('Previous process stopped without closing the timing ledger; preserve checkpoints and audit timing before resuming')
        record['running']=True;write_json(timing_path,timing)
        print(f'Starting long {method} MCMC: {a.chains} chains x {a.steps}, {a.workers} workers',flush=True)
        tasks=[(i,point,np.asarray(base['sampler']['shared_proposal']),a.steps,
                [a.seed,0x434d4153,1 if method=='direct' else 2,i+1],method,a.checkpoint_steps,
                str(output/f'checkpoints/{method}_chain{i}.npz'),
                {'names':base['parameter_names'],'transforms':base['sampler']['transforms']},fingerprint)
               for i,point in enumerate(config['mcmc']['initial'])]
        t=time.perf_counter();complete=False
        try:
            with ProcessPoolExecutor(max_workers=a.workers,mp_context=multiprocessing.get_context('spawn'),
                initializer=example.initialize_worker,initargs=(str(module_dir),method,config['design'],str(output/'gsm.fkem'),
                    survey.data,survey.covariance,config['observation_operator'],config['survey_data']['likelihood'],
                    config.get('priors'),config.get('inference_parameters'),config.get('emulate_observed',False),
                    config.get('emulator_trust_region'),base['sampler']['transforms'])) as pool:
                paths=list(pool.map(chain_worker,tasks))
            complete=True
        finally:
            elapsed=time.perf_counter()-t;record['seconds']+=elapsed;record['attempts'].append({'seconds':elapsed,'completed':complete})
            record['running']=False;write_json(timing_path,timing)
        arrays=[];probs=[];accepted=[];solver_calls=0
        for path in paths:
            with np.load(path,allow_pickle=False) as d:
                arrays.append(d['chain']);probs.append(d['log_probability']);accepted.append(int(d['accepted'])/a.steps)
                solver_calls+=int(d['solver_evaluations'])
        np.savez_compressed(output/f'{method}_chain.npz',chain=np.array(arrays),log_probability=np.array(probs),
            acceptance=accepted,burn=a.burn,parameter_names=base['parameter_names'],elapsed_seconds=record['seconds'],
            solver_evaluations=solver_calls,initial=config['mcmc']['initial'],proposal=base['sampler']['shared_proposal'],
            sampler_transforms=json.dumps(base['sampler']['transforms']))
        print(f'Finished {method}: {record["seconds"]:.3f} s, {solver_calls} native solver calls',flush=True)
    if all((output/f'{m}_chain.npz').exists() for m in ('direct','emulator')):
        summarize(output,base,config,timing,setup_seconds,module_dir)


if __name__=='__main__':
    main()

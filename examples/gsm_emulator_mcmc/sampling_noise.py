#!/usr/bin/env python3
"""Separate finite-chain differences from emulator target changes.

Evaluate the emulator/direct density ratio at saved direct posterior draws.
Direct fallback has ratio one, so its saved direct density can be replayed
without another CLASS call. Self-normalized importance reweighting then gives
paired estimates of the change in posterior summaries. Circular block
bootstrap preserves within-chain autocorrelation. These are finite-sample
diagnostics, not proof of identical posteriors or absent theory systematics.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np

import run as example

PROJECT=Path(__file__).resolve().parents[2]


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def sorted_quantile(values, weights, probability=.5):
    """Inverse empirical CDF; values must be sorted, weights nonnegative."""
    cumulative=np.cumsum(weights)
    if cumulative[-1]<=0:raise ValueError('Quantile requires positive total weight')
    return float(values[min(np.searchsorted(cumulative,probability*cumulative[-1],side='left'),len(values)-1)])


def block_counts(chains, draws, length, rng):
    length=min(length,draws)
    count=np.empty((chains,draws),dtype=int)
    for i in range(chains):
        starts=rng.integers(draws,size=(draws+length-1)//length)
        indices=((starts[:,None]+np.arange(length))%draws).ravel()[:draws]
        count[i]=np.bincount(indices,minlength=draws)
    return count.ravel()


def paired_analysis(direct, emulator, log_ratio, names, *, common_random_numbers=False,
                    block_lengths=(256,512,1024), replicates=256, seed=217):
    if direct.shape!=emulator.shape or direct.shape[:2]!=log_ratio.shape:
        raise ValueError('Expected matching chains/draws and one density ratio per direct draw')
    if not np.all(np.isfinite(log_ratio)) or not np.all(np.isfinite(direct)) or not np.all(np.isfinite(emulator)):
        raise ValueError('Analysis requires finite draws and density ratios')
    chains,draws,dimensions=direct.shape
    d,e=direct.reshape(-1,dimensions),emulator.reshape(-1,dimensions)
    weights=np.exp(log_ratio.ravel()-log_ratio.max())
    weights/=weights.mean()
    order_d,order_e=np.argsort(d,axis=0),np.argsort(e,axis=0)
    values_d,values_e=np.take_along_axis(d,order_d,axis=0),np.take_along_axis(e,order_e,axis=0)
    sigma=d.std(axis=0,ddof=1);ones=np.ones(len(d))
    if len(names)!=dimensions or np.any(sigma<=0):
        raise ValueError('Parameter names must match varying chain coordinates')
    median_d=np.array([sorted_quantile(values_d[:,j],ones) for j in range(dimensions)])
    median_e=np.array([sorted_quantile(values_e[:,j],ones) for j in range(dimensions)])
    median_weighted=np.array([sorted_quantile(values_d[:,j],weights[order_d[:,j]]) for j in range(dimensions)])
    mean_shift=(weights@d/weights.sum()-d.mean(axis=0))/sigma
    observed=(median_e-median_d)/sigma
    target=(median_weighted-median_d)/sigma
    result={'parameters':{name:{'observed_median_shift_sigma':float(observed[j]),
                'reweighted_median_shift_sigma':float(target[j]),'reweighted_mean_shift_sigma':float(mean_shift[j]),
                'residual_median_shift_sigma':float(observed[j]-target[j])} for j,name in enumerate(names)},
            'quantile_definition':'Inverse weighted empirical CDF; the reported chain tables use interpolated quantiles',
            'common_random_numbers':common_random_numbers,'bootstrap':{},
            'raw_weight_concentration_fraction':float(weights.sum()**2/(len(weights)*np.sum(weights**2))),
            'weight_concentration_note':'This measures importance-weight concentration only; it is not a MCMC ESS',
            'maximum_absolute_log_density_ratio':float(np.max(np.abs(log_ratio)))}
    for length in block_lengths:
        rng=np.random.default_rng([seed,length,0x434d4153])
        boot_target=[];boot_observed=[];boot_mean=[]
        for _ in range(replicates):
            cd=block_counts(chains,draws,length,rng)
            ce=cd if common_random_numbers else block_counts(chains,draws,length,rng)
            wd=cd*weights
            md=np.array([sorted_quantile(values_d[:,j],cd[order_d[:,j]]) for j in range(dimensions)])
            me=np.array([sorted_quantile(values_e[:,j],ce[order_e[:,j]]) for j in range(dimensions)])
            mw=np.array([sorted_quantile(values_d[:,j],wd[order_d[:,j]]) for j in range(dimensions)])
            boot_target.append((mw-md)/sigma);boot_observed.append((me-md)/sigma)
            boot_mean.append((wd@d/wd.sum()-cd@d/cd.sum())/sigma)
        bt,bo,bm=np.array(boot_target),np.array(boot_observed),np.array(boot_mean)
        residual=bo-bt;se=residual.std(axis=0,ddof=1)
        centered=residual-(observed-target)
        standardized=np.divide(centered,se,out=np.zeros_like(centered),where=se>0)
        critical=float(np.quantile(np.max(np.abs(standardized),axis=1),.95))
        lower,upper=observed-target-critical*se,observed-target+critical*se
        details={}
        for j,name in enumerate(names):
            details[name]={'observed_median_mcse_sigma':float(bo[:,j].std(ddof=1)),
                'paired_target_median_mcse_sigma':float(bt[:,j].std(ddof=1)),
                'paired_target_mean_mcse_sigma':float(bm[:,j].std(ddof=1)),
                'target_median_shift_percentile_95_sigma':np.quantile(bt[:,j],[.025,.975]).tolist(),
                'target_mean_shift_percentile_95_sigma':np.quantile(bm[:,j],[.025,.975]).tolist(),
                'residual_median_mcse_sigma':float(se[j]),
                'residual_median_simultaneous_95_sigma':[float(lower[j]),float(upper[j])]}
        result['bootstrap'][str(length)]={'replicates':replicates,'effective_block_length':min(length,draws),
            'parameters':details,'simultaneous_critical_value':critical,
            'all_residual_intervals_include_zero':bool(np.all((lower<=0)&(upper>=0)))}
    return result


def density_ratios(comparison, output, module_dir, verify_cache):
    report=json.loads((comparison/'summary.json').read_text());config=report['configuration']
    for filename,key in [('fkpt2_emulator.py','emulator_workflow_sha256'),('fkpt2_observation.py','observation_code_sha256'),('fkpt2_survey_data.py','survey_data_code_sha256')]:
        if digest(PROJECT/'python'/filename)!=report['provenance'][key]:
            raise ValueError(f'Likelihood source differs from saved chain provenance: {filename}')
    sys.path.insert(0,str(module_dir));import fkpt2
    if digest(fkpt2.__file__)!=report['provenance']['solver_sha256']:
        raise ValueError('Solver differs from chain provenance')
    from fkpt2_observation import HybridModel,ObservedModel,ObservedLikelihood,SurveyObservation
    from fkpt2_survey_data import SurveyData
    survey=SurveyData(dict(config['survey_data'],path=str(comparison/'survey_input.npz')))
    if survey.sha256!=report['survey_data']['sha256']:raise ValueError('Measurement bundle differs')
    design=dict(config['design'],parameters=config.get('inference_parameters',config['design']['parameters']))
    operator=SurveyObservation(design,config['observation_operator']);survey.validate_operator(operator)
    with np.load(comparison/'direct_chain.npz',allow_pickle=False) as f:
        direct=f['chain'][:,int(f['burn']):];direct_logp=f['log_probability'][:,int(f['burn']):]
        names=f['parameter_names'].tolist()
    with np.load(comparison/'emulator_chain.npz',allow_pickle=False) as f:
        emulator=f['chain'][:,int(f['burn']):]
        emulator_logp=f['log_probability'][:,int(f['burn']):]
    identity={'direct_chain':digest(comparison/'direct_chain.npz'),'emulator':digest(comparison/'gsm.fkem'),
              'input':survey.sha256,'configuration':hashlib.sha256(json.dumps(config,sort_keys=True).encode()).hexdigest()}
    cache=output/'likelihood_reweighting.npz'
    if cache.exists():
        with np.load(cache,allow_pickle=False) as f:
            if json.loads(str(f['identity']))!=identity:raise ValueError('Density-ratio cache differs')
            checks=json.loads(str(f['checks']))
            if ('maximum_saved_emulator_log_density_replay_error' in checks and
                checks['fresh_direct_cache_checks']>=verify_cache and checks['fresh_emulator_cache_checks']>=verify_cache):
                return direct,emulator,f['log_ratio'],names,checks
    class ReplayFallback(Exception):pass
    class ReplayDirect:
        s,ells=operator.s,operator.ells
        evaluations=0
        def predict(self,theta):raise ReplayFallback()
    raw=fkpt2.Emulator(comparison/'gsm.fkem')
    if tuple(names)!=raw.parameter_names:raise ValueError('Parameter order differs')
    model=raw if config.get('emulate_observed') else ObservedModel(raw,operator)
    hybrid=HybridModel(model,ReplayDirect(),np.asarray(list(design['parameters'].values())),config.get('emulator_trust_region'))
    likelihood=ObservedLikelihood(hybrid,survey.data,survey.covariance,config['survey_data']['likelihood'],config.get('priors'))
    points=direct.reshape((-1,len(names)));saved=direct_logp.ravel()
    exact=ObservedLikelihood(ObservedModel(example.DirectGSM(design),operator),survey.data,survey.covariance,
                            config['survey_data']['likelihood'],config.get('priors'))
    rng=np.random.default_rng([20261126,0x434d4153,123])
    indices=rng.choice(len(points),size=min(verify_cache,len(points)),replace=False)
    differences=[abs(exact(points[i])-saved[i]) for i in indices]
    maximum=max(differences,default=0.)
    if maximum>1e-8:raise ValueError(f'Saved direct log densities failed replay validation: {maximum}')
    replay_emulator=ObservedLikelihood(HybridModel(model,exact.model,np.asarray(list(design['parameters'].values())),
        config.get('emulator_trust_region')),survey.data,survey.covariance,config['survey_data']['likelihood'],config.get('priors'))
    emulator_points=emulator.reshape((-1,len(names)))
    emulator_indices=rng.choice(len(emulator_points),size=min(verify_cache,len(emulator_points)),replace=False)
    emulator_errors=[abs(replay_emulator(emulator_points[i])-emulator_logp.ravel()[i]) for i in emulator_indices]
    emulator_maximum=max(emulator_errors,default=0.)
    if emulator_maximum>1e-8:raise ValueError(f'Saved emulator log densities failed replay validation: {emulator_maximum}')
    ratios=[];fallback=0
    for i,(point,logp) in enumerate(zip(points,saved)):
        try:ratio=likelihood(point)-logp
        except ReplayFallback:ratio=0.;fallback+=1
        ratios.append(ratio)
        if (i+1)%10000==0:print(f'Reweighted {i+1}/{len(points)} saved direct draws',flush=True)
    checks={'fresh_direct_cache_checks':len(indices),'maximum_saved_log_density_replay_error':maximum,
            'fresh_emulator_cache_checks':len(emulator_indices),'maximum_saved_emulator_log_density_replay_error':emulator_maximum,
            'direct_fallback_points_replayed':fallback,'draws':len(points)}
    ratio=np.asarray(ratios).reshape(direct.shape[:2])
    np.savez_compressed(cache,log_ratio=ratio,identity=json.dumps(identity),checks=json.dumps(checks))
    return direct,emulator,ratio,names,checks


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--comparison',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--module-dir',type=Path);p.add_argument('--replicates',type=int,default=256)
    p.add_argument('--blocks',type=int,nargs='+',default=[256,512,1024]);p.add_argument('--verify-cache',type=int,default=4)
    a=p.parse_args()
    if a.replicates<20 or min(a.blocks)<1 or a.verify_cache<1:p.error('Use >=20 bootstrap replicates, positive blocks and >=1 cache check')
    comparison,output=a.comparison.resolve(),a.output.resolve();output.mkdir(parents=True,exist_ok=True)
    report=json.loads((comparison/'summary.json').read_text());started=time.perf_counter()
    module_dir=(a.module_dir or Path(report['provenance']['solver_binary']).parent).resolve()
    d,e,ratio,names,checks=density_ratios(comparison,output,module_dir,a.verify_cache)
    result=paired_analysis(d,e,ratio,names,common_random_numbers=report['sampler'].get('common_random_numbers',True),
                          block_lengths=a.blocks,replicates=a.replicates)
    result.update(cache_validation=checks,comparison=str(comparison),chains=d.shape[0],retained_per_chain=d.shape[1],
                  analysis_seconds=time.perf_counter()-started,source_sha256=digest(__file__),
                  scope='Empirical importance reweighting and circular-block bootstrap for the fixed direct/hybrid likelihoods')
    (output/'sampling_noise.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    for name,v in result['parameters'].items():
        print(name,'observed median shift',v['observed_median_shift_sigma'],
              'paired target median/mean shifts',v['reweighted_median_shift_sigma'],v['reweighted_mean_shift_sigma'])
    print(f'Saved {output/"sampling_noise.json"}',flush=True)


if __name__=='__main__':main()

#!/usr/bin/env python3
"""Compare saved CMASS Metropolis, HMC and NUTS draws using ArviZ ESS/MCSE.

Postprocessing is separate from sampling timers. ESS/s includes discarded
warmup and process startup for every method. No raw draw-count speedups.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys

import numpy as np


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--metropolis',type=Path,required=True)
    p.add_argument('--hamiltonian',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--analysis-deps',type=Path,help='Optional isolated ArviZ installation')
    p.add_argument('--long-reference',type=Path,help='Optional archived longer direct-chain comparison directory')
    a=p.parse_args()
    if a.analysis_deps:sys.path.insert(0,str(a.analysis_deps.resolve()))
    import arviz as az
    from diagnose_chains import diagnose
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from scipy.stats import gaussian_kde
    a.output.mkdir(parents=True,exist_ok=True)
    mc_identity=json.loads((a.metropolis/'run_identity.json').read_text())
    ham_identity=json.loads((a.hamiltonian/'run_identity.json').read_text())
    if ham_identity['target']!='emulator':
        p.error('This report expects the hybrid endpoint target; direct-corrected Hamiltonian chains need separate labels')
    left,right=mc_identity['configuration'],ham_identity['analysis']
    for key in ['design','observation_operator','inference_parameters','priors',
                'emulate_observed','emulator_trust_region']:
        if left.get(key)!=right.get(key):raise ValueError(f'Analysis differs across samplers: {key}')
    for mc_key,ham_key in [('solver_sha256','native_sha256'),('model_sha256','model_sha256'),
                           ('input_sha256','survey_sha256')]:
        if mc_identity[mc_key]!=ham_identity['provenance'][ham_key]:raise ValueError('Benchmark artifacts differ')
    if left['survey_data']['likelihood']!=right['survey_data']['likelihood']:
        raise ValueError('Finite-covariance likelihood differs')
    if not np.array_equal(left['mcmc']['initial'],ham_identity['sampling']['initial']):
        raise ValueError('Starting states differ')
    if left['mcmc']['workers']!=ham_identity['sampling']['workers']:
        raise ValueError('Worker counts differ')
    paths={'direct_metropolis':a.metropolis/'direct_chain.npz',
           'hybrid_metropolis':a.metropolis/'emulator_chain.npz',
           'hybrid_hmc':a.hamiltonian/'hmc_chain.npz','hybrid_nuts':a.hamiltonian/'nuts_chain.npz'}
    labels=['Direct GSM / Metropolis','Hybrid / Metropolis','Hybrid / HMC','Hybrid / NUTS']
    report={'arviz_version':az.__version__,'methods':{},'comparison':{},
        'ess_definition':'ArviZ rank-normalized bulk ESS and tail ESS (minimum of 5% and 95% quantile ESS)',
        'runtime_definition':'Sequential method wall time with equal workers, including process startup, discarded warmup and production',
        'target':'HMC/NUTS and hybrid Metropolis share the original radius-5.5 hybrid; direct Metropolis uses native CLASS/GSM everywhere',
        'streams':'Independent streams across methods and chains; common starting states',
        'sources':['https://jmlr.org/papers/volume15/hoffman14a/hoffman14a.pdf',
                   'https://arxiv.org/abs/2202.03876']}
    draws={};rows=[];efficiency=[]
    for method,path in paths.items():
        entry=diagnose(path)
        with np.load(path,allow_pickle=False) as d:
            burn=int(d['burn']);chain=d['chain'];names=d['parameter_names'].tolist()
            retained=chain[:,burn:];seconds=float(d['elapsed_seconds']);draws[method]=retained
            entry.update(seconds=seconds,minutes=seconds/60,solver_evaluations=int(d['solver_evaluations']),
                         warmup_per_chain=burn,retained_draws=int(np.prod(retained.shape[:2])))
            if 'gradient_calls' in d:
                entry['gradient_calls']=int(d['gradient_calls']);entry['endpoint_calls']=int(d['endpoint_calls'])
                entry['native_fraction_of_endpoint_calls']=entry['solver_evaluations']/entry['endpoint_calls']
                entry['phase_diagnostics']={}
                for phase,select in [('warmup',slice(0,burn)),('production',slice(burn,None))]:
                    attempt=d['correction_attempted'][:,select];accepted=d['outer_accept'][:,select]
                    prob=d['outer_accept_probability'][:,select]
                    energies=d['energy'][:,select]
                    before=np.zeros(chain.shape[0]) if phase=='warmup' else d['native_calls_cumulative'][:,burn-1]
                    last=d['native_calls_cumulative'][:,burn-1] if phase=='warmup' else d['native_calls_cumulative'][:,-1]
                    entry['phase_diagnostics'][phase]={
                        'divergences':int(d['divergent'][:,select].sum()),
                        'max_depth_hits':int(d['max_depth'][:,select].sum()),
                        'mean_leapfrogs':float(d['leapfrogs'][:,select].mean()),
                        'mean_accept_stat':float(d['accept_stat'][:,select].mean()),
                        'endpoint_correction_attempts':int(attempt.sum()),
                        'endpoint_correction_acceptance':float(accepted.sum()/max(1,attempt.sum())),
                        'mean_endpoint_correction_probability':float(prob[attempt].mean()) if attempt.any() else None,
                        'position_movement_fraction':float(accepted.mean()),
                        'native_fallback_calls':int(np.sum(last-before)),
                        'step_sizes':d['step_size'][:,select][:,-1].tolist(),
                        'proposal_energy_bfmi_per_chain':(np.mean(np.diff(energies,axis=1)**2,axis=1)/np.var(energies,axis=1)).tolist(),
                        'bfmi_scope':'Energy of the smooth neural proposal; descriptive under endpoint correction'}
                entry['production_step_size_fixed']=bool(np.all(d['step_size'][:,burn:]==d['step_size'][:,burn,None]))
            else:
                entry['likelihood_calls']=int(chain.shape[0]*(chain.shape[1]+1))
                entry['acceptance_per_chain']=d['acceptance'].tolist()
                entry['native_fraction_of_likelihood_calls']=entry['solver_evaluations']/entry['likelihood_calls']
        for j,name in enumerate(names):
            v=entry['parameters'][name];x=retained[:,:,j]
            v.update(q16=float(np.quantile(x,.16)),q84=float(np.quantile(x,.84)),mean=float(x.mean()),
                     bulk_ess_per_second=v['bulk_ess']/seconds,tail_ess_per_second=v['tail_ess']/seconds)
            rows.append([method,name,*[v[k] for k in ['median','q16','q84','std','rank_rhat','bulk_ess','tail_ess',
                                                     'median_mcse','bulk_ess_per_second','tail_ess_per_second']]])
        v=list(entry['parameters'].values())
        entry.update(maximum_rank_rhat=max(x['rank_rhat'] for x in v),
            minimum_bulk_ess=min(x['bulk_ess'] for x in v),minimum_tail_ess=min(x['tail_ess'] for x in v),
            minimum_bulk_ess_per_second=min(x['bulk_ess_per_second'] for x in v),
            median_bulk_ess_per_second=float(np.median([x['bulk_ess_per_second'] for x in v])),
            minimum_tail_ess_per_second=min(x['tail_ess_per_second'] for x in v))
        report['methods'][method]=entry
        efficiency.append([method,seconds,entry['retained_draws'],entry['maximum_rank_rhat'],entry['minimum_bulk_ess'],
                           entry['minimum_tail_ess'],entry['minimum_bulk_ess_per_second'],
                           entry['median_bulk_ess_per_second'],entry['minimum_tail_ess_per_second'],entry['solver_evaluations']])
    reference=report['methods']['direct_metropolis']['parameters']
    for method,entry in report['methods'].items():
        if method=='direct_metropolis':continue
        comparison={}
        for name,v in entry['parameters'].items():
            r=reference[name];difference=v['median']-r['median'];error=float(np.hypot(v['median_mcse'],r['median_mcse']))
            comparison[name]={'median_shift_in_direct_sigma':difference/r['std'],
                'interval_width_ratio':(v['q84']-v['q16'])/(r['q84']-r['q16']),
                'combined_median_mcse':error,'difference_in_combined_median_mcse':difference/error}
        report['comparison'][method]=comparison
        entry['sampling_speedup_vs_direct']=report['methods']['direct_metropolis']['seconds']/entry['seconds']
        for ref in ['direct_metropolis','hybrid_metropolis']:
            entry[f'bulk_ess_rate_ratio_vs_{ref}']={name:v['bulk_ess_per_second']/report['methods'][ref]['parameters'][name]['bulk_ess_per_second']
                                                  for name,v in entry['parameters'].items()}
    report['setup']=json.loads((a.hamiltonian/'setup.json').read_text())
    setup=report['setup'];direct_seconds=report['methods']['direct_metropolis']['seconds']
    report['cost_comparison']={}
    for method in ['hybrid_hmc','hybrid_nuts']:
        sampling=report['methods'][method]['seconds']
        reused=sampling+setup['seconds'];prepared=reused+setup['model_preparation_seconds_reused']
        historical=prepared+setup['historical_posterior_acquisition_seconds']
        report['cost_comparison'][method]={'sampling_plus_current_setup_seconds':reused,
            'including_archived_model_preparation_seconds':prepared,
            'including_historical_posterior_acquisition_seconds':historical,
            'speedup_including_model_preparation':direct_seconds/prepared,
            'speedup_including_historical_acquisition':direct_seconds/historical,
            'scope':'Accounting cases using measured archived costs; not a new cold-start experiment. Direct Metropolis also reuses calibrated proposal parameters.'}
    report['configuration']=json.loads((a.hamiltonian/'run_identity.json').read_text())
    if a.long_reference:
        historical=json.loads((a.long_reference/'summary.json').read_text())
        for key in ['design','observation_operator','inference_parameters','priors']:
            if historical['configuration'].get(key)!=right.get(key):raise ValueError('Long reference analysis differs')
        if historical['configuration']['survey_data']['likelihood']!=right['survey_data']['likelihood']:
            raise ValueError('Long reference covariance likelihood differs')
        if (historical['provenance']['solver_sha256']!=mc_identity['solver_sha256'] or
            historical['survey_data']['sha256']!=mc_identity['input_sha256']):
            raise ValueError('Long reference solver/data differ')
        ref=diagnose(a.long_reference/'direct_chain.npz')
        with np.load(a.long_reference/'direct_chain.npz',allow_pickle=False) as d:
            for j,name in enumerate(names):
                values=d['chain'][:,int(d['burn']):,j]
                ref['parameters'][name].update(q16=float(np.quantile(values,.16)),q84=float(np.quantile(values,.84)))
        ref['path']=str(a.long_reference.resolve());ref['comparison']={}
        for method in ['hybrid_hmc','hybrid_nuts']:
            ref['comparison'][method]={}
            for name,v in report['methods'][method]['parameters'].items():
                r=ref['parameters'][name];delta=v['median']-r['median']
                error=float(np.hypot(v['median_mcse'],r['median_mcse']))
                ref['comparison'][method][name]={'median_shift_in_direct_sigma':delta/r['std'],
                    'difference_in_combined_median_mcse':delta/error,
                    'interval_width_ratio':(v['q84']-v['q16'])/(r['q84']-r['q16'])}
        ref['scope']='Secondary constraint precision check; historical wall time is not substituted into the fresh matched benchmark'
        report['long_reference']=ref
    report['checks']={'all_rank_rhat_below_1_01':bool(all(e['maximum_rank_rhat']<1.01 for e in report['methods'].values())),
                      'all_bulk_and_tail_ess_above_400':bool(all(min(e['minimum_bulk_ess'],e['minimum_tail_ess'])>400 for e in report['methods'].values())),
                      'no_production_divergences':bool(all(e.get('phase_diagnostics',{}).get('production',{}).get('divergences',0)==0 for e in report['methods'].values()))}
    (a.output/'comparison.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    with (a.output/'constraints.csv').open('w',newline='') as f:
        w=csv.writer(f);w.writerow(['method','parameter','median','q16','q84','std','rank_rhat','bulk_ess','tail_ess','median_mcse',
                                    'bulk_ess_per_second','tail_ess_per_second']);w.writerows(rows)
    with (a.output/'efficiency.csv').open('w',newline='') as f:
        w=csv.writer(f);w.writerow(['method','seconds','retained_draws','maximum_rank_rhat','minimum_bulk_ess','minimum_tail_ess',
                                    'minimum_bulk_ess_per_second','median_bulk_ess_per_second','minimum_tail_ess_per_second','native_calls']);w.writerows(efficiency)
    colors=['#222222','#3081bd','#d87922','#299556']
    fig,axes=plt.subplots(2,4,figsize=(14,6.8))
    for j,name in enumerate(names):
        ax=axes.flat[j];scale=1e9 if name=='class.A_s' else 1.
        allvalues=np.concatenate([x[:,:,j].ravel()*scale for x in draws.values()])
        low,high=np.quantile(allvalues,[.002,.998]);grid=np.linspace(low,high,250)
        for (method,chain),label,color in zip(draws.items(),labels,colors):
            values=chain[:,:,j].ravel()*scale
            ax.plot(grid,gaussian_kde(values[::max(1,len(values)//12000)])(grid),color=color,label=label,lw=1.6)
        ax.set_xlabel(('10⁹ ' if scale!=1 else '')+name);ax.set_ylabel('Posterior density');ax.grid(alpha=.15)
    axes.flat[-1].axis('off');handles,legend=axes.flat[0].get_legend_handles_labels()
    axes.flat[-1].legend(handles,legend,loc='center',frameon=False)
    fig.suptitle('CMASS NGC: identical data, covariance, priors and AP/binning; native fallback retained')
    fig.tight_layout();fig.savefig(a.output/'constraints.png',dpi=170);plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(11,4.5))
    for ax,key,title in [(axes[0],'seconds','Sampling wall time (seconds, log scale)'),
                         (axes[1],'minimum_bulk_ess_per_second','Minimum parameter bulk ESS / second')]:
        values=[report['methods'][m][key] for m in paths]
        ax.bar(np.arange(4),values,color=colors);ax.set_xticks(np.arange(4),['Direct MH','Hybrid MH','Hybrid HMC','Hybrid NUTS'],rotation=20)
        ax.set_ylabel(title);ax.set_yscale('log');ax.grid(axis='y',alpha=.2)
        for i,v in enumerate(values):ax.text(i,v*1.05,f'{v:.3g}',ha='center',va='bottom')
        ax.set_ylim(top=max(values)*1.5)
    fig.suptitle('Eight workers each; wall time includes warmup and startup')
    fig.tight_layout();fig.savefig(a.output/'efficiency.png',dpi=170);plt.close(fig)
    for row in efficiency:print(row)
    print('Checks:',report['checks'])


if __name__=='__main__':main()

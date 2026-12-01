#!/usr/bin/env python3
"""Compare an archived CMASS hybrid with fresh posterior-trained/direct fits."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--reference',type=Path,required=True)
    parser.add_argument('--comparison',type=Path,required=True)
    parser.add_argument('--training',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();args.output.mkdir(parents=True,exist_ok=True)
    load=lambda p:json.loads(p.read_text())
    old,new=[load(p/'summary.json') for p in [args.reference,args.comparison]]
    # Relabel inherited reference-only costs in summaries produced before the
    # reporting cleanup. Measured sampling times, counters and draws are fixed.
    if new['configuration'].get('posterior_training'):
        before=args.comparison/'summary_before_reporting_cleanup.json'
        if not before.exists():before.write_text(json.dumps(new,indent=2,allow_nan=False)+'\n')
        rt=new['runtime'];keys=['pilot_seconds','operator_setup_seconds','operator_validation_seconds',
                               'model_load_seconds','proposal_calibration_seconds']
        rt.setdefault('historical_reference_cost_fields',{}).update({k:rt.pop(k) for k in keys if k in rt})
        new['scope']='Measured CMASS NGC: fresh independent direct CLASS/GSM and posterior-trained hybrid fits, identical stated data/covariance/priors/operator.'
        new['reporting_postprocessing']={'source_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            'changes':['Labelled inherited reference-only cost fields','Replaced preparation-directory scope with completed-fit scope'],
            'sampling_times_counters_and_chains_changed':False}
        (args.comparison/'summary.json').write_text(json.dumps(new,indent=2,allow_nan=False)+'\n')
    validation=load(args.training/'pre_sampling_validation.json')
    diagnostics=load(args.comparison/'convergence_arviz.json')
    for key in ['inference_parameters','priors','observation_operator']:
        if old['configuration'][key]!=new['configuration'][key]:raise ValueError(f'Likelihood setting differs: {key}')
    for key in ['solver_sha256','observation_code_sha256','survey_data_code_sha256']:
        if old['provenance'][key]!=new['provenance'][key]:raise ValueError(f'Native model/likelihood differs: {key}')
    if old['survey_data']['sha256']!=new['survey_data']['sha256']:raise ValueError('Survey bundle differs')
    if old['parameter_names']!=new['parameter_names']:raise ValueError('Parameter order differs')
    rows=[]
    for run,report in [('previous',old),('posterior_trained',new)]:
        for method in ['direct','emulator']:
            for name in report['parameter_names']:
                p=report['posterior'][method][name]
                rows.append([run,method,name,p['median'],p['q16'],p['q84'],p['std'],
                             report['comparison'][name]['median_shift_in_direct_sigma']])
    with (args.output/'all_constraints.csv').open('w',newline='') as f:
        writer=csv.writer(f);writer.writerow(['run','method','parameter','median','q16','q84','std','emulator_minus_direct_median_in_direct_sigma']);writer.writerows(rows)
    runtime_rows=[]
    for label,report,method in [('Previous hybrid',old,'emulator'),('Fresh direct',new,'direct'),('Posterior-trained hybrid',new,'emulator')]:
        counts=report['sampler']['evaluations'][method]
        runtime_rows.append({'method':label,'sampling_seconds':report['runtime'][method+'_mcmc_seconds'],
            'likelihood_calls':counts['likelihood_calls'],'native_CLASS_GSM_calls':counts['direct_solver_evaluations'],
            'native_fraction_of_likelihood_calls':counts['direct_solver_evaluations']/counts['likelihood_calls'],
            'workers':report['sampler']['workers_per_method']})
    with (args.output/'runtime_and_calls.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(runtime_rows[0]));writer.writeheader();writer.writerows(runtime_rows)
    result={'scope':'Historical hybrid and fresh direct/posterior-trained fits; same stated CMASS likelihood, full priors, native binary, worker count and chain lengths. Historical and fresh timings were measured in separate executions.',
        'runtime_and_calls':runtime_rows,'new_runtime_accounting':new['runtime'],
        'independent_pre_sampling_validation':validation,
        'maximum_absolute_fresh_median_shift_sigma':max(abs(p['median_shift_in_direct_sigma']) for p in new['comparison'].values()),
        'convergence':{method:{key:diagnostics['methods'][method][key] for key in
            ['maximum_rank_rhat','minimum_bulk_ess','minimum_tail_ess']} for method in ['direct','emulator']},
        'native_call_reduction_from_previous_hybrid':(runtime_rows[0]['native_CLASS_GSM_calls']/runtime_rows[2]['native_CLASS_GSM_calls']
            if runtime_rows[2]['native_CLASS_GSM_calls'] else None),
        'historical_hybrid_over_new_hybrid_time':runtime_rows[0]['sampling_seconds']/runtime_rows[2]['sampling_seconds'],
        'model_hashes':{label:hashlib.sha256((folder/'gsm.fkem').read_bytes()).hexdigest() for label,folder in
                        [('previous',args.reference),('posterior_trained',args.comparison)]},
        'source_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    (args.output/'comparison.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    rt=new['runtime'];labels=['Fresh direct','Previous hybrid','New hybrid','New hybrid\n+ preparation']
    values=[rt['direct_mcmc_seconds'],old['runtime']['emulator_mcmc_seconds'],rt['emulator_mcmc_seconds'],
            rt['emulator_mcmc_seconds']+rt['preparation_seconds']]
    colors=['#235a81','#999999','#d77b21','#278349']
    if 'historical_posterior_dependency_seconds' in rt:
        labels+=['New hybrid\n+ prep + posterior\nacquisition']
        values+=[values[-1]+rt['historical_posterior_dependency_seconds']];colors+=['#715a8d']
    fig,ax=plt.subplots(figsize=(10,4.8),constrained_layout=True)
    bars=ax.bar(labels,np.asarray(values)/60,color=colors)
    ax.set_yscale('log');ax.set_ylabel('Active-system elapsed minutes (log scale)')
    ax.set_title('CMASS: equal chain lengths, eight workers per method')
    for bar,value in zip(bars,values):ax.text(bar.get_x()+bar.get_width()/2,bar.get_height()*1.04,
        f'{value/60:.2f} min',ha='center',va='bottom')
    ax.set_ylim(top=max(values)/60*1.5)
    fig.savefig(args.output/'training_runtime_comparison.png',dpi=180);plt.close(fig)
    print(json.dumps({'runtime_and_calls':runtime_rows,'maximum_fresh_median_shift_sigma':result['maximum_absolute_fresh_median_shift_sigma']},indent=2))


if __name__=='__main__':main()

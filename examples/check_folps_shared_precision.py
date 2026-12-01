#!/usr/bin/env python3
"""Refit cached higher-resolution FOLPS loops and quantify loop residuals."""
import argparse
import json
from pathlib import Path
import shutil
import sys
import numpy as np

PROJECT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(PROJECT/'python'),str(PROJECT/'examples')]
import compare_symmetron_folps as shared
import refit_symmetron_biases as core
import reproduce_symmetron_paper as paper
import audit_symmetron_conventions as audit


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--directory',type=Path,default=PROJECT/'Output_Symmetron_FOLPS_shared_Om0281_z05')
    ap.add_argument('--folps-reference',type=Path,required=True)
    ap.add_argument('--check-n',type=int,default=512)
    ap.add_argument('--starts',type=int,default=24)
    args=ap.parse_args();out=args.directory.resolve()
    data=json.loads((out/'comparison.json').read_text());original=json.loads((out/'fit_results.json').read_text())
    module=audit.public_module(args.folps_reference/'FOLPSnu.py')
    assert core.digest(args.folps_reference/'FOLPSnu.py')==data['public_sha256']
    result=dict(N_primary=data['fftlog_N'],N_check=args.check_n,
        comparison_sha256=core.digest(out/'comparison.json'),main_fit_sha256=core.digest(out/'fit_results.json'),
        public_sha256=data['public_sha256'],script_sha256=core.digest(__file__),fits={},radial_controls={},k2PL_projection={})
    projections=[];parameters=[];fitrows=[]
    for name in shared.MODELS:
        left,_=shared.load_canonical(out,'radial_EdS_nativeNW',name)
        right,_=shared.load_canonical(out,'FOLPS_nativeNW',name)
        k=left['k'];mask=(k>=.04)&(k<=.17)
        result['k2PL_projection'][name]={}
        for i,term in ((2,'dd'),(3,'dt'),(4,'tt')):
            x=k[mask]**2;y=(right['full'][i,mask]-left['full'][i,mask])/left['full'][0,mask]
            coefficient=float(x@y/(x@x));remainder=y-coefficient*x
            item=dict(coefficient_Mpc_over_h_squared=coefficient,max_loop_difference_over_PL=float(np.max(abs(y))),
                max_remainder_over_PL=float(np.max(abs(remainder))))
            result['k2PL_projection'][name][term]=item
            projections.append(dict(model=name,term=term,**item))
        # Optional independently generated radial/angular controls on the same
        # prepared spline; no registered model or production source is changed.
        result['radial_controls'][name]={}
        for tag in ('radial_refined_800','radial_refined_1600','radial_refined_3200','radial_ang40_r1600','radial_ang80_r1600'):
            prefix=out/'tables'/f'{name}_{tag}'
            if not Path(str(prefix)+'_loops.txt').exists():continue
            raw=np.loadtxt(str(prefix)+'_loops.txt');meta=np.loadtxt(str(prefix)+'_constants.txt')
            native=shared.native_table(raw,meta[0],meta[1],right['constants'][0],audit)
            ref=right['full'][:,::15];sel=(raw[:,0]>=.04)&(raw[:,0]<=.17)
            result['radial_controls'][name][tag]=dict(dd_dt_tt_max_error_over_PL=[float(np.max(abs(native[i,sel]-ref[i,sel])/ref[0,sel])) for i in (2,3,4)],
                loops_sha256=core.digest(str(prefix)+'_loops.txt'))
    rows=paper.read_rows(out/'published/figure6_absolute.csv')
    for stage in ('FOLPS_nativeNW','FOLPS_FOLPSNW'):
        models={}
        for name in shared.MODELS:
            v,c=shared.load_canonical(out,stage,name)
            high=dict(np.load(out/'tables'/f'{name}_{stage}_N{args.check_n}.npz'))
            a=shared.table_sigma(high['full'],v['k'],c['sigma2v']);b=shared.table_sigma(high['nw'],v['k'],c['sigma2v'])
            models[name]=shared.templates(core,module,v['k'],a,b,high['linear'],float(v['f0']),c)
            np.savez_compressed(out/'templates'/f'{stage}_N{args.check_n}_{name}.npz',**models[name])
        result['fits'][stage]={}
        for halo in ('halos1','halos2'):
            cases={m:core.data_case(paper,m,models[m],rows,halo,.04,.17,65) for m in shared.MODELS}
            result['fits'][stage][halo]={}
            for group,names in {**{'separate_'+m:(m,) for m in shared.MODELS},'shared_F6_Symmetron':shared.MODELS}.items():
                prior={m:[original['fits'][stage][halo]['nonnegative_power_signed'][group]['metrics'][m]['biases'][key] for key in ('b1','b2')] for m in names}
                prob=core.Problem([cases[m] for m in names],nonnegative_shot=False)
                best,candidates=core.fit_unrestricted(prob,prior,args.starts,1701)
                good=[f for f in candidates if f['success']];assert good
                best=min(good,key=lambda f:f['loss']);best,candidates=core.fit_positive(prob,prior,best,count=10)
                good=[f for f in candidates if f['success']];assert good
                best=core.metrics(prob,min(good,key=lambda f:f['loss']))
                result['fits'][stage][halo][group]=best
                for m,v in best['metrics'].items():
                    old=original['fits'][stage][halo]['nonnegative_power_signed'][group]['metrics'][m]
                    fitrows.append(dict(stage=stage,halo=halo,fit=group,model=m,N_primary=data['fftlog_N'],N_check=args.check_n,
                        old_P0_rms_percent=old['P0']['rms_percent'],new_P0_rms_percent=v['P0']['rms_percent'],
                        old_P2_rms_percent=old['P2']['rms_percent'],new_P2_rms_percent=v['P2']['rms_percent']))
                    parameters.append(dict(stage=stage,halo=halo,fit=group,model=m,**v['biases'],**best['nuisance']))
                print('Refined FFTLog fit:',stage,halo,group,flush=True)
    result=core.plain(result)
    (out/'precision_checks.json').write_text(json.dumps(result,indent=2)+'\n')
    core.save_csv(out/'loop_k2PL_projection.csv',projections)
    core.save_csv(out/'FFTLog_refined_fit_comparison.csv',fitrows)
    core.save_csv(out/'FFTLog_refined_parameters.csv',parameters)
    shutil.copy2(__file__,out/'precision_script_at_compute.py')
    print('Maximum P2 RMS change [percentage points]:',max(abs(x['new_P2_rms_percent']-x['old_P2_rms_percent']) for x in fitrows))


if __name__=='__main__':main()

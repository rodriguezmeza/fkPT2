#!/usr/bin/env python3
"""Validate the common wrapper against native and public RSD entry points."""
import argparse
import importlib
import json
from pathlib import Path
import sys
import numpy as np

PROJECT=Path(__file__).resolve().parents[1]


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--directory',type=Path,default=PROJECT/'Output_Symmetron_FOLPS_shared_Om0281_z05')
    ap.add_argument('--folps-reference',type=Path,required=True)
    ap.add_argument('--backend-path',type=Path)
    args=ap.parse_args();sys.path.insert(0,str(args.backend_path.resolve() if args.backend_path else PROJECT/'python'))
    fkpt2=importlib.import_module('fkpt2');shared=importlib.import_module('compare_symmetron_folps')
    core=importlib.import_module('refit_symmetron_biases');paper=importlib.import_module('reproduce_symmetron_paper')
    audit=importlib.import_module('audit_symmetron_conventions')
    p=args.directory.resolve();data=json.loads((p/'comparison.json').read_text());fits=json.loads((p/'fit_results.json').read_text())
    module=audit.public_module(args.folps_reference/'FOLPSnu.py')
    result=dict(native={},public_RSD={},backend=str(fkpt2.__file__),backend_sha256=core.digest(fkpt2.__file__),
        comparison_sha256=core.digest(p/'comparison.json'),fit_sha256=core.digest(p/'fit_results.json'),script_sha256=core.digest(__file__))
    source=json.loads((Path(data['source'])/'comparison.json').read_text());ki,pi=np.loadtxt(source['input'],unpack=True)
    for halo in ('halos1','halos2'):
        for name in shared.MODELS:
            # The original native and common NLO conventions are related by
            # c_native = c_common * (sigma2_common/sigma2_native)^2.
            f=fits['fits']['fkPT2'][halo]['nonnegative_power_signed']['separate_'+name]
            b=f['metrics'][name]['biases'];v,c=shared.load_canonical(p,'fkPT2',name)
            original=np.loadtxt(p/'tables'/f'{name}_fkPT2_constants.txt')
            nuisance={**f['nuisance'],'ctilde':f['nuisance']['ctilde']*(c['sigma2v']/original[1])**2}
            pars={**source['common_parameters'],**source['gravity'][name],**b,**nuisance,
                'alpha0shot':1.,'alpha2shot':0.,'Nk':21,'numberThreads':4}
            native=fkpt2.compute(ki,pi,parameters=pars)
            native_constants=dict(sigma2v=original[1],Sigma2=original[3],deltaSigma2=original[4])
            common_ir={**native_constants,'Sigma2':c['Sigma2'],'deltaSigma2':c['deltaSigma2']}
            before=paper.reconstruct(native,pars,constants=native_constants)[0]
            after=paper.reconstruct(native,pars,rate='fk',constants=common_ir)[0]
            actual=native.multipoles.copy();actual[:,1:]+=after[:,1:]-before[:,1:]
            model=dict(np.load(p/'templates'/f'fkPT2_{name}.npz'))
            predicted=core.spectrum(model,b['b1'],b['b2'],np.asarray(f['theta']))[::15]
            error=float(np.max(abs(actual[:,1:]-predicted[:,1:])/native.kfunctions[:,27,None]));assert error<1e-6
            result['native'][halo+'/'+name]=error
            for stage in ('FOLPS_nativeNW','FOLPS_FOLPSNW'):
                f=fits['fits'][stage][halo]['nonnegative_power_signed']['separate_'+name]
                b=f['metrics'][name]['biases'];v,c=shared.load_canonical(p,stage,name);k=v['k'];f0=float(v['f0'])
                module.f0=f0;module.kTout=k
                module.TableOut=(k,*v['full'][:25],f0,c['sigma2v'])
                module.TableOut_NW=(k,*v['nw'][:25],f0,c['sigma2v'])
                module.sigma2w=module.sigma2w_NW=c['sigma2v']
                module.interp=lambda q,x,y:shared.spline(x,y,q)
                def common_sigma(q,mu,table):
                    ff=shared.spline(k,v['full'][1]*f0,q)
                    return (1+mu*mu*ff*(2+ff))*c['Sigma2']+mu*mu*ff*ff*(mu*mu-1)*c['deltaSigma2']
                module.Sigma2Total=common_sigma
                pars={**b,**f['nuisance']}
                nu=[pars[x] for x in ('b1','b2','bs2','b3nl','alpha0','alpha2','alpha4','ctilde')]+[1.,0.,pars['pshotp']]
                public=np.column_stack(module.RSDmultipoles(k,nu))
                expected=shared.multipoles(core,module,k,v['full'],v['nw'],f0,c,pars,nmu=8)
                error=float(np.max(abs(public[:,1:]-expected[:,1:])/v['full'][0,:,None]));assert error<1e-9
                result['public_RSD']['/'.join((halo,name,stage))]=error
    (p/'assembly_validation.json').write_text(json.dumps(result,indent=2)+'\n')
    print('Native wrapper max error/PL:',max(result['native'].values()))
    print('Public RSD entry-point max error/PL:',max(result['public_RSD'].values()))


if __name__=='__main__':main()

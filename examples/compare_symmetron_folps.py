#!/usr/bin/env python3
"""Shared-input radial/FFTLog comparison and signed free-bias paper refits.

Public FOLPS is loaded read-only. Growth, full/smooth spectral samples, IR
integrals, angular quadrature and the NLO dispersion convention are supplied
explicitly. EdS radial controls separate time-coefficient choices from the
remaining numerical integration/interpolation/UV-tail differences.
"""
import argparse
import importlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import time
from types import SimpleNamespace

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.special import eval_legendre

PROJECT=Path(__file__).resolve().parents[1]
MODELS=('F6','Symmetron')
STAGES=('fkPT2','radial_LCDM_nativeNW','radial_LCDM_FOLPSNW',
        'radial_EdS_nativeNW','radial_EdS_FOLPSNW','FOLPS_nativeNW','FOLPS_FOLPSNW')
PRIMARY=('fkPT2','FOLPS_nativeNW','FOLPS_FOLPSNW')
TABLE_NAMES=('PL','f_over_f0','loop_dd','loop_dt','loop_tt','Pb1b2','Pb1bs2','Pb22',
    'Pb2bs2','Pbs22','sigma23PL','Pb2theta','Pbs2theta','A11','A21','A22','A32','A33',
    'D11_raw','D12_raw','D22_raw','D23_raw','D42_raw','D43_raw','D44_raw','sigma2v')
IR=dict(bao=105.,ir_cutoff=.4,ir_compensation='kaiser',rate='fk',mu_nodes=16)


def spline(x,y,q):
    return CubicSpline(x,y,bc_type='natural',axis=0)(q)


class NumpyProxy:
    """Synchronize FOLPS' two output-linear-power interpolations only."""
    def __getattr__(self,key):return getattr(np,key)
    @staticmethod
    def interp(q,x,y):return spline(x,y,q)


def table_sigma(table,k,sigma):
    """Change the NLO variance without changing the subtracted D functions."""
    a=np.asarray(table).copy();delta=sigma-a[25]
    a[18]+=k*k*delta*a[0]
    a[20]+=2*k*k*delta*a[1]*a[0]
    a[23]+=k*k*delta*a[1]**2*a[0]
    a[25]=sigma
    return a


def native_table(a,f0,sigma_original,sigma_common,audit):
    table=audit.public_table(a,f0,sigma_original)
    table=np.asarray([np.full(len(a),v) if np.ndim(v)==0 else v for v in table])
    return table_sigma(table,a[:,0],sigma_common)


def angular(module,k,full,nw,f0,constants,mu,pars):
    """Common IR wrapper around the public, unmodified PEFTs expression."""
    module.f0=float(f0);mu=np.asarray(mu)[None,:];u=mu*mu;k=k[:,None]
    fk=full[1,:,None]*f0
    S=(1+u*fk*(2+fk))*constants['Sigma2']+u*fk*fk*(u-1)*constants['deltaSigma2']
    E=np.exp(-k*k*S);K=(pars['b1']+fk*u)**2
    nu=[pars[x] for x in ('b1','b2','bs2','b3nl','alpha0','alpha2','alpha4','ctilde')]+[0.,0.,0.]
    value=K*(nw[0,:,None]+E*(full[0,:,None]-nw[0,:,None])*(1+k*k*S))
    value+=E*module.PEFTs(k,mu,nu,full[:,:,None])+(1-E)*module.PEFTs(k,mu,nu,nw[:,:,None])
    return value+pars.get('pshotp',0.)


def multipoles(core,module,k,full,nw,f0,constants,pars,nmu=16):
    mu,w=np.polynomial.legendre.leggauss(nmu)
    a=angular(module,k,full,nw,f0,constants,mu,pars)
    return np.column_stack((k,core.project(a[:,:,None],mu,w)[:,:,0]))


def templates(core,module,k,full,nw,linear,f0,constants):
    zero=dict(alpha0=0.,alpha2=0.,alpha4=0.,ctilde=0.,pshotp=0.)
    result=dict(k=k,mu=np.linspace(0.,1.,129),linear=linear,f0=np.asarray(f0),
                sigma=np.array([constants[x] for x in ('sigma2v','Sigma2','deltaSigma2')]))
    for mu,w,prefix in ((result['mu'],None,'angular_'),(*np.polynomial.legendre.leggauss(16),'')):
        base=core.coefficients([angular(module,k,full,nw,f0,constants,mu,{**zero,**core.biases(b,d)}) for b,d in core.POINTS])
        u=mu[None,:]**2;q=k[:,None];f=full[1,:,None]*f0
        S=(1+u*f*(2+f))*constants['Sigma2']+u*f*f*(u-1)*constants['deltaSigma2']
        E=np.exp(-q*q*S);mixed=E*full[0,:,None]+(1-E)*nw[0,:,None]
        eft=np.stack([q*q*mixed*eval_legendre(ell,mu)[None,:] for ell in (0,2,4)],axis=-1)
        nlo=core.c_coefficients([(mu[None,:]*q*f0)**4*constants['sigma2v']**2*(b+u*f)**2*mixed for b in (1.,2.,3.)])
        if w is not None:base=core.project(base,mu,w);eft=core.project(eft,mu,w);nlo=core.project(nlo,mu,w)
        result[prefix+'base_fk']=base;result[prefix+'eft_fk']=eft;result[prefix+'nlo_fk']=nlo
    return result


def get_constants(paper,linear,f0):
    return paper.sigma_constants(SimpleNamespace(linear=linear,f0=f0),bao=IR['bao'],ir_cutoff=IR['ir_cutoff'])


def native_probe(args,record,model,eds,separate,nwfile,prefix,nquad=800,nk=301):
    pars={**record['common_parameters'],**record['nuisance']['halos1'],**record['gravity'][model],
        'fnamePS':record['input'],'verbose':0,'numberThreads':args.threads,'nquadSteps':nquad,'Nk':nk}
    command=[str(args.probe.resolve()),f'probe_prefix={prefix}',f'probe_eds={int(eds)}',f'probe_separate={int(separate)}']
    if nwfile:command.append(f'probe_nw={nwfile}')
    command += [f'{key}={value}' for key,value in pars.items()]
    subprocess.run(command,capture_output=True,text=True,check=True)
    return dict(linear=np.loadtxt(str(prefix)+'_linear.txt'),full=np.loadtxt(str(prefix)+'_loops.txt'),
        nw=np.loadtxt(str(prefix)+'_loops_nw.txt'),meta=np.loadtxt(str(prefix)+'_constants.txt'))


def public_run(module,linear,nw,kout,f0,cosmo):
    """Instrument inputs, leaving FFTLog matrices and loop algebra unchanged."""
    x,pk=linear[:,0],linear[:,1];ratio=linear[:,2]/f0
    module.interp=lambda q,x,y:spline(x,y,q)  # common natural cubic sampling
    module.np=NumpyProxy()  # replace the two np.interp output PL calls consistently
    module.Extrapolate_inputpkl=lambda source:(np.asarray(source[0]),np.asarray(source[1]))
    module.fOverf0EH=lambda z,q,om,h,fnu:(q,spline(x,ratio,q),f0)
    module.pknwJ=lambda q,p,h:(q,spline(x,nw,q))
    module.NonLinear((x,pk),(.5,cosmo['Omega_b']*cosmo['h']**2,
        (cosmo['Om']-cosmo['Omega_b'])*cosmo['h']**2,0.,cosmo['h']),
        kminout=float(kout[0]),kmaxout=float(kout[-1]),nk=len(kout),EdSkernels=False)
    np.testing.assert_allclose(module.kTout,kout,rtol=3e-15,atol=0)
    full=np.asarray([*module.TableOut[1:26],np.full(len(kout),module.sigma2w)])
    smooth=np.asarray([*module.TableOut_NW[1:26],np.full(len(kout),module.sigma2w_NW)])
    np.testing.assert_allclose(full[0],spline(x,pk,kout),rtol=3e-15)
    np.testing.assert_allclose(full[1],spline(x,ratio,kout),rtol=3e-15)
    return full,smooth


def prepare(args,core,paper,audit,module,record,out):
    source=args.input_directory.resolve();data=dict(cosmology=record['cosmology'],gravity={m:record['gravity'][m] for m in MODELS},
        input=record['input'],input_sha256=record['input_sha256'],input_metadata_sha256=core.digest(source/'comparison.json'),
        source=str(source),IR=IR,public_source=str(args.folps_reference.resolve()/'FOLPSnu.py'),
        public_sha256=core.digest(args.folps_reference/'FOLPSnu.py'),probe=str(args.probe.resolve()),probe_sha256=core.digest(args.probe),
        script_sha256=core.digest(__file__),native_probe_source_sha256=core.digest(PROJECT/'examples/folps_loop_probe.c'),
        shared_input_policy='Same native-prepared CLASS+MG PL and f arrays; natural cubic sampling, no FOLPS re-extrapolation or renormalization.',
        public_adapters=['same MG growth table replaces neutrino fit','fixed chosen no-wiggle array','same natural cubic sampler including output PL',
            'same IR f(k), BAO=105, cutoff=.4, Kaiser compensation, GL16','common full-spectrum NLO sigma_v; original zero-lag subtraction preserved'],
        fftlog_N=args.fftlog_n,models={},stage_descriptions={
            'fkPT2':'Native time coefficients, native smooth spectrum, native full variance in NW D subtraction',
            'radial_LCDM_nativeNW':'Native time coefficients; separate physical NW D subtraction',
            'radial_LCDM_FOLPSNW':'Native time coefficients; FOLPS smooth input and separate NW subtraction',
            'radial_EdS_nativeNW':'EdS time coefficients; native smooth input and separate NW subtraction',
            'radial_EdS_FOLPSNW':'EdS time coefficients; FOLPS smooth input and separate NW subtraction',
            'FOLPS_nativeNW':'Public FFTLog EdS loops with native smooth input',
            'FOLPS_FOLPSNW':'Public FFTLog EdS loops with FOLPS smooth input'},validation={},convergence={})
    for folder in ('tables','templates','inputs','published','public_reference'):(out/folder).mkdir(exist_ok=True)
    shutil.copy2(__file__,out/'script_at_prepare.py');shutil.copy2(args.folps_reference/'FOLPSnu.py',out/'public_reference/FOLPSnu.py')
    for name in ('figure6_absolute.csv','digitization.json'):shutil.copy2(source/'published'/name,out/'published'/name)
    shutil.copy2(record['input'],out/'inputs/CLASS_z05.dat')
    # Compute the stock public no-wiggle function before installing adapters.
    stock_nw=module.pknwJ
    configs={};linear_inputs={};canonical={};stored={}
    for name in MODELS:
        print('Preparing controlled radial loops:',name,flush=True)
        lin=np.loadtxt(source/'halos1'/name/'linear.txt');linear_inputs[name]=lin
        f0=record['results']['halos1'][name]['f0'];_,pn=stock_nw(lin[:,0],lin[:,1],record['cosmology']['h'])
        path=out/'inputs'/f'{name}_FOLPS_nowiggle.txt';np.savetxt(path,np.c_[lin[:,0],pn],fmt='%.17e')
        np.savetxt(out/'inputs'/f'{name}_shared_PL_growth.txt',lin,fmt='%.17e')
        canonical[name]=(pn,f0);configs[name]={};stored[name]={}
        for label,eds,separate,nwfile in (
            ('fkPT2',False,False,None),('radial_LCDM_nativeNW',False,True,None),
            ('radial_LCDM_FOLPSNW',False,True,path),('radial_EdS_nativeNW',True,True,None),
            ('radial_EdS_FOLPSNW',True,True,path)):
            prefix=out/'tables'/f'{name}_{label}'
            native=native_probe(args,record,name,eds,separate,nwfile,prefix)
            np.testing.assert_allclose(native['linear'][:,:4],lin[:,:4],rtol=4e-14,atol=0)
            if label=='fkPT2':
                for key,file in (('full','kfunctions.txt'),('nw','kfunctions_nw.txt')):
                    np.testing.assert_allclose(native[key],np.loadtxt(source/'halos1'/name/file),rtol=4e-11,atol=1e-8)
            k=native['full'][:,0];f0n=native['meta'][0];np.testing.assert_equal(f0n,f0)
            c=get_constants(paper,native['linear'],f0)
            full=native_table(native['full'],f0,native['meta'][1],c['sigma2v'],audit)
            smooth=native_table(native['nw'],f0,native['meta'][2],c['sigma2v'],audit)
            stored[name][label]=(full,smooth,c,native['linear'])
            configs[name][label]=dict(constants=c,kernel_time_coefficients=native['meta'][6:].tolist(),
                original_sigma2v=float(native['meta'][1]),original_sigma2v_nw=float(native['meta'][2]))
        # Radial convergence control on precisely the same input and kernels.
        low=native_probe(args,record,name,True,True,None,out/'tables'/f'{name}_radial600',nquad=600,nk=21)
        ref=np.loadtxt(out/'tables'/f'{name}_radial_EdS_nativeNW_loops.txt')[::15]
        data['convergence'][name]=dict(radial600_vs800_max_loop_delta_over_PL=float(np.max(abs(low['full'][:,1:27]-ref[:,1:27])/ref[:,27,None])))
    for N in (args.fftlog_n,args.check_fftlog_n):
        print('Building public FFTLog matrices:',N,flush=True);module.Matrices(N)
        for name in MODELS:
            lin=linear_inputs[name];pn,f0=canonical[name];k=stored[name]['fkPT2'][0].shape[-1]
            kout=np.loadtxt(out/'tables'/f'{name}_fkPT2_loops.txt')[:,0]
            for label,pnw in (('FOLPS_nativeNW',lin[:,4]),('FOLPS_FOLPSNW',pn)):
                print('Public loops:',N,name,label,flush=True)
                t,tn=public_run(module,lin,pnw,kout,f0,record['cosmology'])
                newlin=lin.copy();newlin[:,4]=pnw;c=get_constants(paper,newlin,f0)
                np.savez_compressed(out/'tables'/f'{name}_{label}_N{N}.npz',full=t,nw=tn,linear=newlin)
                t=table_sigma(t,kout,c['sigma2v']);tn=table_sigma(tn,kout,c['sigma2v'])
                if N==args.fftlog_n:
                    stored[name][label]=(t,tn,c,newlin);configs[name][label]=dict(constants=c)
                else:
                    a,b,_,_=stored[name][label]
                    mask=(kout>=.04)&(kout<=.17)
                    data['convergence'][name][label+f'_N{args.fftlog_n}_vs{N}_max_loop_delta_over_PL']=float(np.max(abs(t[2:25,mask]-a[2:25,mask])/a[0,mask]))
    # Store canonical PEFT tables and quadratic co-evolution templates for all stages.
    for name in MODELS:
        data['models'][name]=configs[name]
        for stage,(full,nw,c,lin) in stored[name].items():
            k=np.loadtxt(out/'tables'/f'{name}_fkPT2_loops.txt')[:,0]
            np.savez_compressed(out/'tables'/f'{name}_{stage}_canonical.npz',k=k,full=full,nw=nw,linear=lin,
                f0=canonical[name][1],constants=np.array([c[x] for x in ('sigma2v','Sigma2','deltaSigma2')]))
            model=templates(core,module,k,full,nw,lin,canonical[name][1],c)
            np.savez_compressed(out/'templates'/f'{stage}_{name}.npz',**model)
            # Independent PEFT evaluation at a non-anchor bias/nuisance vector.
            b,d=1.83,-.73;theta=np.array([15.,-25.,13.,-.7,-127.]);pars={**core.biases(b,d),**dict(zip(core.NAMES,core.TRANSFORM@theta))}
            expected=multipoles(core,module,k,full,nw,canonical[name][1],c,pars)
            actual=core.spectrum(model,b,d,theta)
            error=float(np.max(abs(expected[:,1:]-actual[:,1:])/full[0,:,None]));assert error<1e-9
            data['validation'][stage+'/'+name]=dict(template_error_over_PL=error)
    (out/'comparison.json').write_text(json.dumps(core.plain(data),indent=2)+'\n')
    return data


def load_canonical(out,stage,name):
    v=dict(np.load(out/'tables'/f'{name}_{stage}_canonical.npz'))
    c=dict(zip(('sigma2v','Sigma2','deltaSigma2'),v['constants']))
    return v,c


def fit_all(args,core,paper,module,data,out):
    if (out/'fit_results.json').exists():raise RuntimeError('Completed fits exist; use --stage plot or a new output')
    rows=paper.read_rows(out/'published/figure6_absolute.csv')
    saved=dict(settings=dict(range=[.04,.17],samples=65,starts=args.starts,co_evolution=True,
        b1_lower=1e-6,b2_bounds='unbounded',shot_bounds='signed unbounded',shared_parameters=core.NAMES,
        biases='Independent per gravity model, including shared-EFT fits',IR=IR),
        source_sha256=core.digest(__file__),comparison_sha256=core.digest(out/'comparison.json'),
        fits={},derivative_checks={},PEFT_validation={},angular_quadrature_checks={},nonlinear_global_optimality_proven=False)
    oldpath=PROJECT/'Output_Symmetron_IR_audited_fits_Om0281_z05/fit_results.json'
    old=json.loads(oldpath.read_text()) if oldpath.exists() else None
    parameter_rows=[];curves=[]
    groups={**{'separate_'+m:(m,) for m in MODELS},'shared_F6_Symmetron':MODELS}
    for stage in STAGES:
        models={m:dict(np.load(out/'templates'/f'{stage}_{m}.npz')) for m in MODELS}
        saved['fits'][stage]={}
        for halo in ('halos1','halos2'):
            saved['fits'][stage][halo]={p:{} for p in ('unrestricted_signed','nonnegative_power_signed')}
            cases={m:core.data_case(paper,m,models[m],rows,halo,.04,.17,65) for m in MODELS}
            prior={m:[old['fits']['nonnegative_power_signed'][halo]['separate_'+m]['metrics'][m]['biases'][key] for key in ('b1','b2')]
                if old else [1.5,1.] for m in MODELS}
            for group,names in groups.items():
                prob=core.Problem([cases[m] for m in names],nonnegative_shot=False)
                best,starts=core.fit_unrestricted(prob,prior,args.starts,1701)
                good=[v for v in starts if v['success']]
                if not good:raise RuntimeError((stage,halo,group,'no converged least-squares fit'))
                best=min(good,key=lambda x:x['loss']);un=core.metrics(prob,best);un['multistart']=starts
                best,candidates=core.fit_positive(prob,prior,best,count=10)
                good=[v for v in candidates if v['success']]
                if not good:raise RuntimeError((stage,halo,group,'no converged angular-positive fit'))
                best=min(good,key=lambda x:x['loss']);positive=core.metrics(prob,best);positive['multistart']=candidates
                if stage in PRIMARY:
                    mm,found=core.fit_minimax(prob,prior,best,positive=True,count=6)
                    good=[v for v in found if v['success']]
                    if not good:raise RuntimeError((stage,halo,group,'no converged minimax fit'))
                    mm=min(good,key=lambda x:x['best_found_worst_percent'])
                    positive['minimax']=core.metrics(prob,mm)
                    positive['minimax']['multistart']=found
                saved['fits'][stage][halo]['unrestricted_signed'][group]=un
                saved['fits'][stage][halo]['nonnegative_power_signed'][group]=positive
                key='/'.join((stage,halo,group))
                saved['derivative_checks'][key]=core.check_derivatives(prob,np.asarray(positive['z']))
                folder=out/'fits'/stage/halo/group;folder.mkdir(parents=True,exist_ok=True)
                for policy,f in (('unrestricted_signed',un),('nonnegative_power_signed',positive)):
                    for name,metric in f['metrics'].items():
                        b=metric['biases'];pars={**b,**f['nuisance']};v,c=load_canonical(out,stage,name)
                        direct=multipoles(core,module,v['k'],v['full'],v['nw'],float(v['f0']),c,pars)
                        predicted=core.spectrum(models[name],b['b1'],b['b2'],np.asarray(f['theta']))
                        error=float(np.max(abs(direct[:,1:]-predicted[:,1:])/v['full'][0,:,None]));assert error<1e-8
                        saved['PEFT_validation'][key+'/'+policy+'/'+name]=error
                        np.savetxt(folder/f'{name}_{policy}.txt',predicted,header='k P0 P2 P4',fmt='%.15e')
                        parameter_rows.append(dict(stage=stage,halo=halo,policy=policy,fit=group,model=name,**b,**f['nuisance']))
                        for i,item in enumerate(cases[name]['layout']):
                            q=item['k'];pred=q*np.interp(q,predicted[:,0],predicted[:,i+1])
                            curves.extend(dict(stage=stage,halo=halo,policy=policy,fit=group,model=name,ell=item['ell'],k=float(x),
                                paper_kP=float(ref),fit_kP=float(y),residual_percent=float(100*(y/ref-1))) for x,ref,y in zip(q,item['reference'],pred))
                        if policy=='nonnegative_power_signed' and stage in PRIMARY:
                            finer=multipoles(core,module,v['k'],v['full'],v['nw'],float(v['f0']),c,pars,nmu=32)
                            mask=(v['k']>=.04)&(v['k']<=.17)
                            saved['angular_quadrature_checks'][key+'/'+name]=float(np.max(abs(finer[mask,1:3]-predicted[mask,1:3])/v['full'][0,mask,None]))
                print('Fit:',stage,halo,group,'P2 RMS', {m:round(v['P2']['rms_percent'],5) for m,v in positive['metrics'].items()},flush=True)
            for policy,gs in saved['fits'][stage][halo].items():
                separate=sum(gs['separate_'+m]['loss'] for m in MODELS)
                shared=gs['shared_F6_Symmetron'];assert shared['loss']>=separate-1e-4
                shared['sharing_penalty_percent']=100*(shared['loss']/separate-1)
            (out/'fit_checkpoint.json').write_text(json.dumps(core.plain(saved),indent=2)+'\n')
    core.save_csv(out/'fitted_parameters.csv',parameter_rows);core.save_csv(out/'curves.csv',curves)
    saved=core.plain(saved);(out/'fit_results.json').write_text(json.dumps(saved,indent=2)+'\n')
    shutil.copy2(__file__,out/'script_at_fit.py')


def plot_all(core,paper,module,data,out):
    d=json.loads((out/'fit_results.json').read_text());plt=paper.plt
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'svg.fonttype':'none'})
    # Compare paper fits with the numerical decomposition kept separate.
    for shared in (False,True):
        fig,axes=plt.subplots(2,2,figsize=(12,7.8),sharex=True)
        fig.subplots_adjust(left=.09,right=.98,bottom=.13,top=.78,hspace=.28,wspace=.24)
        fig.suptitle('Identical-input fkPT2 and public FOLPS refits',x=.09,y=.97,ha='left',fontsize=17,weight='bold')
        fig.text(.09,.925,'Ωm = 0.281, z = 0.5 | same CLASS PL, f(k), IR prescription and NLO convention | signed shot; co-evolution',fontsize=9.5)
        fig.text(.09,.89,('Shared F6/Symmetron EFT vector within each implementation.' if shared else 'Separate nuisance fits for each model and implementation.')+
            ' Biases remain independent.',fontsize=9)
        for j,halo in enumerate(('halos1','halos2')):
            for i,ell in enumerate((0,2)):
                ax=axes[i,j]
                for name in MODELS:
                    for stage,ls in (('fkPT2','-'),('FOLPS_nativeNW',':'),('FOLPS_FOLPSNW','--')):
                        group='shared_F6_Symmetron' if shared else 'separate_'+name
                        f=d['fits'][stage][halo]['nonnegative_power_signed'][group];b=f['metrics'][name]['biases']
                        model=dict(np.load(out/'templates'/f'{stage}_{name}.npz'));t=core.spectrum(model,b['b1'],b['b2'],np.asarray(f['theta']))
                        rows=paper.read_rows(out/'published/figure6_absolute.csv');x,y=paper.reference_curve(rows,halo,name,ell)
                        q=np.linspace(.04,.17,401);ref=np.interp(q,x,y)
                        ax.plot(q,100*(q*np.interp(q,t[:,0],t[:,i+1])/ref-1),color=core.COLORS[name],ls=ls,lw=1.7,
                            label=core.LABELS[name]+' / '+{'fkPT2':'fkPT2','FOLPS_nativeNW':'FOLPS (native smooth)',
                                'FOLPS_FOLPSNW':'FOLPS (own smooth)'}[stage])
                ax.axhline(0,color='gray',lw=.8);ax.grid(alpha=.2);ax.set_xlim(.04,.17);ax.set_title(f'{halo.capitalize()} · $P_{ell}$')
                ax.set_ylabel('(fit / paper − 1) [%]')
                if i==1:ax.set_xlabel(r'$k\ [h\,\mathrm{Mpc}^{-1}]$')
        fig.legend(*axes[0,0].get_legend_handles_labels(),loc='upper center',bbox_to_anchor=(.53,.865),ncol=3,fontsize=8.2,frameon=False)
        fig.text(.09,.035,'Solid: fkPT2; dotted: FOLPS with native no-wiggle; dashed: FOLPS with its own no-wiggle. Total angular power ≥ 0.',fontsize=8.5)
        fig.text(.09,.014,'Reference: arXiv:2506.09304v3 Fig. 6 (CC BY 4.0). Raster curves; descriptive residuals, not statistical significance.',fontsize=8.3)
        paper.save(fig,out,'shared_nuisance_residuals' if shared else 'separate_fit_residuals')
    # Fixed-nuisance telescoping decomposition of the implementation difference.
    pairs=(('radial_LCDM_nativeNW','fkPT2','NW variance policy','#8c939e'),
           ('radial_EdS_nativeNW','radial_LCDM_nativeNW','Time coefficients','#009e73'),
           ('FOLPS_nativeNW','radial_EdS_nativeNW','FFTLog − radial (matched EdS)','#0072b2'),
           ('FOLPS_FOLPSNW','FOLPS_nativeNW','No-wiggle split','#cc79a7'))
    decomposition=[];loop_rows=[];summary=[]
    # Use one common F6 table vector per halo. No refitting in this decomposition.
    src=json.loads((Path(data['source'])/'comparison.json').read_text())
    fig,axes=plt.subplots(2,2,figsize=(12,7.5),sharex=True)
    fig.subplots_adjust(left=.09,right=.98,bottom=.13,top=.78,hspace=.27,wspace=.25)
    fig.suptitle('Where the fixed-nuisance implementation difference arises',x=.09,y=.97,ha='left',fontsize=16,weight='bold')
    fig.text(.09,.925,'Halos1 | matched CLASS spectra, MG growth and IR settings | common F6-table nuisance vector',fontsize=10)
    for j,name in enumerate(MODELS):
        spectra={};k=None
        for stage in STAGES:
            v,c=load_canonical(out,stage,name);k=v['k']
            spectra[stage]=multipoles(core,module,k,v['full'],v['nw'],float(v['f0']),c,src['nuisance']['halos1'])
        delta_sum=np.zeros_like(spectra['fkPT2'][:,1:])
        for a,b,label,color in pairs:
            delta=spectra[a][:,1:]-spectra[b][:,1:];delta_sum+=delta
            for i,ell in enumerate((0,2)):
                ax=axes[i,j];ax.plot(k,100*delta[:,i]/spectra['fkPT2'][:,i+1],label=label,color=color,lw=1.6)
        np.testing.assert_allclose(delta_sum,spectra['FOLPS_FOLPSNW'][:,1:]-spectra['fkPT2'][:,1:],rtol=1e-12,atol=1e-9)
        for i,ell in enumerate((0,2)):
            ax=axes[i,j];ax.plot(k,100*(spectra['FOLPS_FOLPSNW'][:,i+1]/spectra['fkPT2'][:,i+1]-1),color='#20242b',lw=1.7,label='Total difference')
            ax.set_xlim(.04,.17);ax.set_title(core.LABELS[name]+f' · $P_{ell}$');ax.set_ylabel('ΔP / native baseline [%]');ax.grid(alpha=.2);ax.axhline(0,color='gray',lw=.7)
            if i==1:ax.set_xlabel(r'$k\ [h\,\mathrm{Mpc}^{-1}]$')
        for halo in ('halos1','halos2'):
            spectra={}
            for stage in STAGES:
                v,c=load_canonical(out,stage,name)
                spectra[stage]=multipoles(core,module,k,v['full'],v['nw'],float(v['f0']),c,src['nuisance'][halo])
            for a,b,label,_ in pairs:
                mask=(k>=.04)&(k<=.17)
                for col,ell in ((1,0),(2,2),(3,4)):
                    delta=100*(spectra[a][:,col]-spectra[b][:,col])/spectra['fkPT2'][:,col]
                    summary.append(dict(halo=halo,model=name,component=label,ell=ell,max_absolute_percent=float(np.max(abs(delta[mask])))))
                    decomposition.extend(dict(halo=halo,model=name,component=label,ell=ell,k=float(q),delta_over_native_percent=float(v)) for q,v in zip(k,delta))
        # Compare already-subtracted physical loop columns, normalized to PL.
        left,_=load_canonical(out,'radial_EdS_nativeNW',name);right,_=load_canonical(out,'FOLPS_nativeNW',name)
        for split in ('full','nw'):
            a,b=left[split].copy(),right[split].copy()
            for t in (a,b):
                t[18]-=k*k*t[25]*t[0];t[20]-=2*k*k*t[25]*t[1]*t[0];t[23]-=k*k*t[25]*t[1]**2*t[0]
            for i in range(2,25):
                loop_rows.extend(dict(model=name,split=split,term=TABLE_NAMES[i].replace('_raw',''),k=float(q),radial=float(v),FFTLog=float(w),delta_over_PL=float((w-v)/p))
                    for q,v,w,p in zip(k,a[i],b[i],left['full'][0]))
    fig.legend(*axes[0,0].get_legend_handles_labels(),loc='upper center',bbox_to_anchor=(.53,.87),ncol=2,fontsize=8.5,frameon=False)
    fig.text(.09,.035,'Components sum to the total. Matched-EdS differences include numerical integration, interpolation and UV-tail treatment.',fontsize=8.5)
    fig.text(.09,.014,'A scheme/component difference is not itself an implementation error. Nuisance refits are shown separately.',fontsize=8.5)
    paper.save(fig,out,'implementation_decomposition')
    core.save_csv(out/'decomposition_curves.csv',decomposition);core.save_csv(out/'decomposition_summary.csv',summary);core.save_csv(out/'loop_integral_comparison.csv',loop_rows)
    write_report(core,data,d,summary,out)


def write_report(core,data,fit,summary,out):
    lines=['Shared-input public FOLPS / fkPT2 comparison at Omega_m=.281','='*66,'',
        'z=.5; Omega_b=.046,h=.697,n_s=.971,sigma8(z=0)=.848. CLASS spectrum is unchanged.',
        'Gravity fixed: F6 |fR0|=1e-6; Symmetron beta0=1,m0=1 h/Mpc,a_ssb=.5.',
        'Public FOLPS is a read-only dated source with an explicitly recorded SHA256, not the unpublished modified code of the paper.',
        'Identical prepared PL and f(k) samples are supplied to both integration methods; no independent FOLPS growth fit or normalization.',
        'The common natural cubic sampler also replaces public output linear interpolation. No public re-extrapolation is applied.',
        'IR: f(k), BAO=105 Mpc/h, cutoff=.4 h/Mpc, Kaiser compensation, 16-point angular quadrature.',
        'For each chosen smooth spectrum, displacement integrals are computed once and used identically for radial and FFTLog tables.',
        'Native and FOLPS no-wiggle arrays are each used as actual loop inputs, rather than changed only in the damping formula.',
        'Each model uses one common full-spectrum sigma_v in the NLO counterterm. Original D-function zero-lag subtractions are preserved.',
        'EdS radial controls keep exactly the same MG growth. The public EdSkernels=True switch is NOT used: it would discard f(k).',
        'The remaining matched-EdS difference includes numerical quadrature/FFTLog, interpolation and finite/analytic UV-tail treatment.',
        'Radial integration samples the native grid; public FFTLog uses its original 1e-7..100 h/Mpc expansion domain.',
        'Fit P0/P2 on .04<=k<=.17 at 65 common samples/multipole; independent b1,b2 per model; co-evolution imposed at every trial.',
        'alpha0,alpha2,alpha4,ctilde and signed constant Pshot are unbounded. Bias b1>=1e-6; b2 unbounded.',
        'Both unrestricted and nonnegative-total-angular-power (129x129 grid) fits are retained. Sharing applies only to five EFT/shot coefficients within each halo.',
        'Same digitized paper curves and pixel weights as earlier fits; not independent measurements or a covariance. No statistical rejection of sharing.',
        'Reported nonlinear minimax fits are best found, not proven global bounds. P4 has no published reference here.','',
        'Primary least-squares fits with nonnegative angular power','-'*66]
    for stage in STAGES:
        lines+=['',stage]
        for halo,policies in fit['fits'][stage].items():
            gs=policies['nonnegative_power_signed']
            for group,f in gs.items():
                for name,m in f['metrics'].items():
                    b=m['biases'];lines.append(f"{halo} {group:24} {name:10} b1={b['b1']:.7g} b2={b['b2']:.7g} P0_RMS={m['P0']['rms_percent']:.5f}% P2_RMS={m['P2']['rms_percent']:.5f}% Pshot={f['nuisance']['pshotp']:.7g}")
                if 'sharing_penalty_percent' in f:lines.append(f"  shared-vs-separate weighted-square penalty={f['sharing_penalty_percent']:.5f}%")
    lines+=['','Fixed F6-table nuisance decomposition: maximum absolute component [%]','-'*70]
    for row in summary:
        if row['ell']!=4:lines.append(f"{row['halo']} {row['model']:10} P{row['ell']} {row['component']:36} {row['max_absolute_percent']:.6f}%")
    lines+=['','Convergence and validation','-'*28,json.dumps(data['convergence'],indent=2),
        f"Max direct public PEFT/template error / PL={max(fit['PEFT_validation'].values()):.3e}",
        f"Max GL16/32 fitted P0/P2 difference / PL={max(fit['angular_quadrature_checks'].values()):.3e}",
        f"Max analytic-Jacobian discrepancy={max(fit['derivative_checks'].values()):.3e}",
        'comparison.json and fit_results.json retain complete settings, controls, fits and validation.',
        'fitted_parameters.csv includes both policies and all shared/separate fits; loop_integral_comparison.csv contains physical subtracted loop terms.',
        'Earlier comparison and fit outputs and the external public source were preserved.']
    if (out/'precision_checks.json').exists():
        precision=json.loads((out/'precision_checks.json').read_text())
        lines+=['','Additional precision controls','-'*30,
            'precision_checks.json retains 800/1600/3200 radial and 10/40/80 angular controls on the same prepared spline.',
            'These checks use experimental probe copies; registered models and native physical defaults are unchanged.',
            'The dominant dd/dt/tt loop difference is approximately k^2 PL. The table below subtracts its best common k^2 coefficient.',
            'The remaining difference is not assigned uniquely to a single numerical-tail or regularization choice.']
        for name,terms in precision['k2PL_projection'].items():
            for term,item in terms.items():
                lines.append(f"{name} {term}: max loop difference/PL={item['max_loop_difference_over_PL']:.6g}; after k^2 PL projection={item['max_remainder_over_PL']:.6g}.")
        changes=[]
        for stage,halos in precision['fits'].items():
            for halo,groups in halos.items():
                for group,f in groups.items():
                    for name,m in f['metrics'].items():
                        old=fit['fits'][stage][halo]['nonnegative_power_signed'][group]['metrics'][name]
                        changes.append(abs(m['P2']['rms_percent']-old['P2']['rms_percent']))
        lines.append(f"FFTLog N={precision['N_primary']} -> {precision['N_check']}: largest fitted P2 RMS change={max(changes):.6g} percentage points.")
    if (out/'assembly_validation.json').exists():
        checked=json.loads((out/'assembly_validation.json').read_text())
        lines+=[f"Native RSD/common wrapper max difference / PL={max(checked['native'].values()):.3e}",
            f"Public RSD/common wrapper max difference / PL at the same 8-point rule={max(checked['public_RSD'].values()):.3e}"]
    differences=[]
    for halo in ('halos1','halos2'):
        for name in MODELS:
            a=fit['fits']['radial_EdS_nativeNW'][halo]['nonnegative_power_signed']['separate_'+name]['metrics'][name]
            b=fit['fits']['FOLPS_nativeNW'][halo]['nonnegative_power_signed']['separate_'+name]['metrics'][name]
            differences.extend(abs(a[ell]['rms_percent']-b[ell]['rms_percent']) for ell in ('P0','P2'))
    lines+=['','Interpretation','-'*20,
        f"Matched-EdS/native-smooth separate fits: largest P0/P2 RMS difference between radial and FFTLog={max(differences):.6g} percentage points.",
        'The matched-loop difference is largely absorbed by the free EFT/bias/shot coefficients.',
        'Changing to public no-wiggle tables produces a modest additional change, and leaves percent-level oscillatory residuals.',
        'Both implementations therefore retain the discrepancy with the digitized paper under the same supplied cosmology/growth/IR inputs.',
        'This experiment does not identify the authors\' unpublished input spectrum or modified pipeline, and does not establish a new native bug.']
    (out/'comparison_report.txt').write_text('\n'.join(lines)+'\n')


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--input-directory',type=Path,default=PROJECT/'Output_Symmetron_IR_audited_inputs_Om0281_z05')
    ap.add_argument('--output',type=Path,default=PROJECT/'Output_Symmetron_FOLPS_shared_Om0281_z05')
    ap.add_argument('--folps-reference',type=Path,required=True)
    ap.add_argument('--probe',type=Path,default=Path('/tmp/fkpt2-folps-loop-probe'))
    ap.add_argument('--backend-path',type=Path)
    ap.add_argument('--threads',type=int,default=4)
    ap.add_argument('--fftlog-n',type=int,default=256)
    ap.add_argument('--check-fftlog-n',type=int,default=512)
    ap.add_argument('--starts',type=int,default=24)
    ap.add_argument('--stage',choices=('prepare','fit','plot','all'),default='all')
    args=ap.parse_args();out=args.output.resolve();source=args.input_directory.resolve()
    if out==source or out in source.parents or source in out.parents:ap.error('Use separate non-nested input/output directories')
    if args.fftlog_n<128 or args.check_fftlog_n<=args.fftlog_n:ap.error('Require check FFTLog resolution > primary resolution >= 128')
    sys.path.insert(0,str(args.backend_path.resolve() if args.backend_path else PROJECT/'python'))
    fkpt2=importlib.import_module('fkpt2');paper=importlib.import_module('reproduce_symmetron_paper')
    core=importlib.import_module('refit_symmetron_biases');audit=importlib.import_module('audit_symmetron_conventions')
    record=json.loads((source/'comparison.json').read_text())
    assert record['cosmology']['Om']==.281 and core.digest(record['input'])==record['input_sha256']
    out.mkdir(parents=True,exist_ok=True)
    module=audit.public_module(args.folps_reference.resolve()/'FOLPSnu.py')
    if args.stage in ('prepare','all'):
        if (out/'comparison.json').exists():ap.error('Completed preparation exists; use --stage fit/plot or a new output')
        data=prepare(args,core,paper,audit,module,record,out)
    else:data=json.loads((out/'comparison.json').read_text())
    if args.stage in ('fit','all'):fit_all(args,core,paper,module,data,out)
    if args.stage in ('plot','all'):plot_all(core,paper,module,data,out)
    print('Saved shared-input FOLPS comparison to',out,flush=True)


if __name__=='__main__':main()

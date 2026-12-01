#!/usr/bin/env python3
"""Free per-model IR variance amplitudes against the separate-BAO paper fits.

Sigma2 and deltaSigma2 -> A_IR times their computed values. Apply the same
amplitude in the exponent and the Kaiser-weighted one-loop compensation;
leave sigma2v, loops, gravity and input normalization unchanged. One A_IR
per gravity model is shared across its two halo bins. Test fixed separate
BAO pairs and a joint BAO/IR refit, with signed shot noise and co-evolution.
"""
import argparse
from collections import OrderedDict
import csv
import importlib
import json
from pathlib import Path
import shutil
import sys
import tempfile
from types import SimpleNamespace

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.optimize import least_squares, minimize
from scipy.special import eval_legendre
from scipy.stats import qmc

import fit_symmetron_bao as bao
import fit_symmetron_bao_separate as split

PROJECT=bao.PROJECT
MODELS=bao.MODELS
HALOS=bao.HALOS
POLICIES=split.POLICIES
SHARING=split.SHARING
CASES=('fixed_bao','joint_bao')


def scaled_ir(constants,amplitude):
    if not np.isfinite(amplitude) or amplitude<0:raise ValueError('Require a finite nonnegative IR variance amplitude')
    return {**constants,'Sigma2':amplitude*constants['Sigma2'],'deltaSigma2':amplitude*constants['deltaSigma2']}


class DampingEmulator(split.ModelEmulator):
    def __init__(self,*args):
        super().__init__(*args);self.table_cache=OrderedDict()

    def model(self,name,parameters,angular=True):
        alpha,Aw,A_IR=map(float,parameters);key=(name,alpha,Aw,A_IR,bool(angular))
        if key not in self.model_cache:
            tablekey=(name,alpha,Aw)
            if tablekey not in self.table_cache:
                self.table_cache[tablekey]=self.tables(name,alpha,Aw)
                while len(self.table_cache)>24:self.table_cache.popitem(last=False)
            self.table_cache.move_to_end(tablekey)
            full,nw,linear,f0,constants=self.table_cache[tablekey]
            self.model_cache[key]=bao.fast_template(self.core,full,nw,linear,f0,scaled_ir(constants,A_IR),with_angular=angular)
            while len(self.model_cache)>32:self.model_cache.popitem(last=False)
        self.model_cache.move_to_end(key)
        return self.model_cache[key]


class IRDamping(split.SeparateBAO):
    def __init__(self,emulator,core,paper,rows,shared,choice,prior,ir_max,default_amplitude=1.):
        self.e=emulator;self.core=core;self.choice=choice;self.shared=shared
        self.fixed={m:(prior['spectral'][m]['alpha_bao'],prior['spectral'][m]['wiggle_amplitude'],default_amplitude) for m in MODELS}
        self.coordinates=[(m,i) for m in MODELS for i in ((2,) if choice=='fixed_bao' else (0,1,2))]
        self.free=[i for m,i in self.coordinates];self.nspec=len(self.free)
        self.specs=[(h,MODELS) for h in HALOS] if shared else [(h,(m,)) for h in HALOS for m in MODELS]
        base={m:emulator.model(m,self.fixed[m]) for m in MODELS}
        self.refs={(h,m):core.data_case(paper,m,base[m],rows,h,.04,.17,65) for h in HALOS for m in MODELS}
        self.offsets=[];self.active=[];low=[];high=[];start=self.nspec
        for h,names in self.specs:
            p=core.Problem([self.refs[h,m] for m in names],nonnegative_shot=False)
            self.offsets.append(slice(start,start+p.size));start+=p.size
            self.active.append([x.copy() for x in p.active]);low.extend(p.lower);high.extend(p.upper)
        lower=[emulator.grids[m]['nodes'][0] if i==0 else 0. for m,i in self.coordinates]
        upper=[emulator.grids[m]['nodes'][-1] if i==0 else (3. if i==1 else ir_max) for m,i in self.coordinates]
        self.lower=np.r_[lower,low];self.upper=np.r_[upper,high];self.size=start;self.cache=OrderedDict()
        z=np.array([self.fixed[m][i] for m,i in self.coordinates]);ps=self.states(z,False)
        self.y=np.concatenate([p.y for p in ps]);self.error=np.concatenate([p.error for p in ps])

    def spectral(self,z):
        pars={m:list(self.fixed[m]) for m in MODELS}
        for j,(m,i) in enumerate(self.coordinates):pars[m][i]=float(z[j])
        return {m:tuple(x) for m,x in pars.items()}

    def initial(self,parameters,blocks,jitter=0,positive=False):
        z=np.zeros(self.size);z[:self.nspec]=[parameters[m][i] for m,i in self.coordinates]
        for p,sl,block in zip(self.states(z,positive),self.offsets,blocks):
            bs=np.asarray(block)[:2*p.n].copy()
            if jitter:bs[::2]*=1.03;bs[1::2]=jitter
            z[sl]=p.conditional(bs,positive=positive)
        return z

    def embed_prior(self,fit):
        old=np.asarray(fit['z']);assert len(old)-4==self.size-self.nspec
        parameters={m:(fit['spectral'][m]['alpha_bao'],fit['spectral'][m]['wiggle_amplitude'],1.) for m in MODELS}
        return np.r_[[parameters[m][i] for m,i in self.coordinates],old[4:]]

    def embed_fixed(self,fit):
        parameters={m:(fit['spectral'][m]['alpha_bao'],fit['spectral'][m]['wiggle_amplitude'],fit['spectral'][m]['ir_amplitude']) for m in MODELS}
        return np.r_[[parameters[m][i] for m,i in self.coordinates],np.asarray(fit['z'])[2:]]

    def describe(self,fit):
        z=np.asarray(fit['z']);pars=self.spectral(z);groups={};metrics={h:{} for h in HALOS}
        for (h,names),p,sl in zip(self.specs,self.states(z,True),self.offsets):
            f=self.core.metrics(p,dict(z=z[sl],loss=float(np.sum(p.residual(z[sl])**2))))
            groups[h+'/'+','.join(names)]=f
            for m,v in f['metrics'].items():metrics[h][m]={**v,'nuisance':f['nuisance']}
        spectral={m:dict(alpha_bao=pars[m][0],wiggle_amplitude=pars[m][1],ir_amplitude=pars[m][2],normalization=self.e.spectrum.norm(*pars[m][:2])) for m in MODELS}
        boundaries={f'{m}/{("alpha_bao","wiggle_amplitude","ir_amplitude")[i]}':('lower' if z[j]-self.lower[j]<1e-4 else 'upper')
            for j,(m,i) in enumerate(self.coordinates) if min(z[j]-self.lower[j],self.upper[j]-z[j])<1e-4}
        return {**fit,'spectral':spectral,'loss':float(np.sum(self.residual(z)**2)),'groups':groups,'metrics':metrics,
            'angular_minimum_over_PL':min(g['angular_minimum_over_PL'] for g in groups.values()),'boundary_parameters':boundaries}


def fit_ir(joint,prior,count,previous=None):
    positive=prior[POLICIES[1]];blocks=[np.asarray(g['z']) for g in positive['groups'].values()]
    seeds=[joint.embed_prior(prior[p]) for p in POLICIES]
    if previous:
        seeds=[joint.embed_fixed(previous[p]) for p in POLICIES]+seeds
    amplitude_seeds=[(.0,.0),(.2,.2),(.5,.5),(2.,2.),(4.,4.),(8.,8.),(.2,3.),(3.,.2),(0.,2.),(2.,0.)]
    for i,amplitudes in enumerate(amplitude_seeds):
        pars={m:(*joint.fixed[m][:2],min(A,joint.upper[joint.coordinates.index((m,2))])) for m,A in zip(MODELS,amplitudes)}
        seeds.append(joint.initial(pars,blocks,jitter=0 if i<7 else (-2 if i%2 else 2)))
    for row in qmc.Sobol(joint.nspec,scramble=True,seed=2871).random_base2(5):
        if len(seeds)>=count:break
        x=joint.lower[:joint.nspec]+row*(joint.upper[:joint.nspec]-joint.lower[:joint.nspec])
        pars={m:list(joint.fixed[m]) for m in MODELS}
        for j,(m,i) in enumerate(joint.coordinates):pars[m][i]=x[j]
        seeds.append(joint.initial(pars,blocks))
    found=[]
    for i,z in enumerate(seeds[:count]):
        sol=least_squares(joint.residual,z,jac=joint.jacobian,bounds=(joint.lower,joint.upper),x_scale='jac',
            ftol=2e-10,xtol=2e-10,gtol=2e-7,max_nfev=850)
        found.append(dict(z=sol.x,loss=float(np.sum(joint.residual(sol.x)**2)),success=bool(sol.success),message=sol.message,
            evaluations=sol.nfev,optimality=float(sol.optimality),start=i))
        print('LS',joint.shared,joint.choice,i+1,'loss',found[-1]['loss'],'parameters',joint.spectral(sol.x),flush=True)
    good=[f for f in found if f['success']];assert good
    un={**min(good,key=lambda f:f['loss']),'multistart':found}
    starts=sorted(good,key=lambda f:f['loss'])[:5]+[dict(z=joint.embed_prior(positive))]
    candidates=[]
    for i,seed in enumerate(starts):
        parameters=joint.spectral(seed['z']);bs=[np.asarray(seed['z'][sl]) for sl in joint.offsets]
        z=joint.initial(parameters,bs,positive=True)
        for refinement in range(8):
            sol=minimize(lambda x:float(np.sum(joint.residual(x)**2)/(2*len(joint.y))),z,
                jac=lambda x:joint.jacobian(x).T@joint.residual(x)/len(joint.y),method='SLSQP',
                bounds=list(zip(joint.lower,joint.upper)),constraints=dict(type='ineq',fun=joint.angular,jac=joint.angular_jac),
                options=dict(ftol=2e-9,maxiter=850))
            z=sol.x;added,minimum=joint.refine(z)
            if not added:break
        if minimum>=-2e-7:
            candidates.append(dict(z=z.copy(),loss=float(np.sum(joint.residual(z)**2)),success=bool(sol.success),message=sol.message,
                angular_minimum_over_PL=minimum,iterations=sol.nit,refinement=refinement,start=i))
        print('Positive',joint.shared,joint.choice,i+1,'success',sol.success,'loss',float(np.sum(joint.residual(z)**2)),'parameters',joint.spectral(z),flush=True)
    good=[f for f in candidates if f['success']];assert good
    pos={**min(good,key=lambda f:f['loss']),'multistart':candidates}
    return {p:joint.describe(f) for p,f in zip(POLICIES,(un,pos))}


def fit_all(args,core,paper,emulator,prior,metadata,out):
    if (out/'fit_results.json').exists():raise RuntimeError('Completed fits exist; use validate/plot or a new output')
    rows=paper.read_rows(args.common_directory/'published/figure6_absolute.csv')
    data=dict(separate_bao_directory=str(args.separate_bao_directory),prior_fit_sha256=core.digest(args.separate_bao_directory/'fit_results.json'),
        common_directory=str(args.common_directory),preparation_sha256=core.digest(args.common_directory/'preparation.json'),
        source_sha256=core.digest(__file__),loop_builder_sha256=core.digest(bao.__file__),separate_builder_sha256=core.digest(split.__file__),
        starts=args.starts,fits={},nested_checks={},derivative_checks={},cosmology=metadata['cosmology'],gravity=metadata['gravity'],IR=metadata['IR'],
        IR_amplitude_definition='Sigma2 and deltaSigma2 multiplied by A_IR in exponent AND one-loop compensation; sigma2v unchanged',
        IR_amplitude_bounds=[0.,args.ir_max],sharing='One independent A_IR per gravity model shared across both halo bins',
        fit_range=[.04,.17],samples_per_multipole=65,normalization=metadata['normalization'],nonlinear_global_optimality_proven=False)
    out.mkdir(parents=True,exist_ok=True)
    for sharing in SHARING:
        data['fits'][sharing]={};data['nested_checks'][sharing]={}
        controls=prior['fits'][sharing]
        for case in CASES:
            joint=IRDamping(emulator,core,paper,rows,sharing==SHARING[1],case,controls[POLICIES[1]],args.ir_max)
            data['nested_checks'][sharing][case]={}
            for p,f in controls.items():
                error=abs(float(np.sum(joint.residual(joint.embed_prior(f))**2))/f['loss']-1)
                assert error<2e-10,error
                data['nested_checks'][sharing][case][p]=error
            results=fit_ir(joint,controls,args.starts,previous=data['fits'][sharing].get('fixed_bao') if case=='joint_bao' else None)
            for p,f in results.items():
                assert f['loss']<=controls[p]['loss']+1e-3
                if case=='joint_bao':assert f['loss']<=data['fits'][sharing]['fixed_bao'][p]['loss']+1e-3
                data['derivative_checks'][sharing+'/'+case+'/'+p]=bao.derivative_check(joint,f['z'])
                for m in MODELS:
                    sp=f['spectral'][m];model=emulator.model(m,(sp['alpha_bao'],sp['wiggle_amplitude'],sp['ir_amplitude']),False)
                    for h in HALOS:
                        v=f['metrics'][h][m];b=v['biases'];nu=v['nuisance']
                        theta=np.linalg.solve(core.TRANSFORM,np.array([nu[key] for key in core.NAMES]))
                        table=core.spectrum(model,b['b1'],b['b2'],theta)
                        folder=out/'fits'/sharing/case/p/h;folder.mkdir(parents=True,exist_ok=True)
                        np.savetxt(folder/f'{m}.txt',table,header='k P0 P2 P4',fmt='%.15e')
            data['fits'][sharing][case]=results
            (out/'fit_checkpoint.json').write_text(json.dumps(core.plain(data),indent=2)+'\n')
            print('Finished',sharing,case,results[POLICIES[1]]['spectral'],'loss',results[POLICIES[1]]['loss'],flush=True)
    (out/'fit_results.json').write_text(json.dumps(core.plain(data),indent=2)+'\n')
    for src,name in ((__file__,'script_at_fit.py'),(bao.__file__,'loop_builder_at_fit.py'),(split.__file__,'separate_builder_at_fit.py')):shutil.copy2(src,out/name)


def validate(args,core,paper,record,emulator,metadata,out):
    data=json.loads((out/'fit_results.json').read_text());s=emulator.spectrum
    assert data['source_sha256']==core.digest(out/'script_at_fit.py')
    assert data['prior_fit_sha256']==core.digest(args.separate_bao_directory/'fit_results.json')
    result=dict(fit_sha256=core.digest(out/'fit_results.json'),script_sha256=core.digest(__file__),checks={},
        max_jacobian_error=max(data['derivative_checks'].values()),nested_checks=data['nested_checks'])
    norm_errors=[];quad_mu,quad_w=np.polynomial.legendre.leggauss(32)
    with tempfile.TemporaryDirectory(prefix='fkpt2-free-ir-check-') as temp:
        for sharing,cases in data['fits'].items():
            for case,policies in cases.items():
                for policy,f in policies.items():
                    assert f['success']
                    if policy==POLICIES[1]:assert f['angular_minimum_over_PL']>=-2e-7
                    for m in MODELS:
                        sp=f['spectral'][m];alpha,Aw,A_IR=(sp[k] for k in ('alpha_bao','wiggle_amplitude','ir_amplitude'))
                        full,nw=s.powers(m,alpha,Aw)
                        raw=bao.probe(args,record,m,(s.k,full),(s.k,nw),Path(temp),nk=21)
                        ef,en,linear,f0,constants=emulator.tables(m,alpha,Aw)
                        actual={key:bao.change_zero_lag(raw[key],raw['meta'][1],constants['sigma2v'],f0) for key in ('full','nw')}
                        mask=(ef[::15,0]>=.04)&(ef[::15,0]<=.17)
                        error=max(float(np.max(abs(pred[::15,1:28]-actual[key][:,1:28])[mask]/actual[key][mask,27,None])) for key,pred in (('full',ef),('nw',en)))
                        assert error<2e-7,error
                        growth=float(np.max(abs(raw['linear'][:,2:4]/s.linears[m][:,2:4]-1)));assert growth<4e-14
                        np.testing.assert_allclose(raw['linear'][:,1],full,rtol=3e-14)
                        np.testing.assert_allclose(raw['linear'][:,4],nw,rtol=3e-14)
                        integral=paper.sigma_constants(SimpleNamespace(linear=raw['linear'],f0=f0),bao=105.)
                        ir_error=max(abs(integral[k]/constants[k]-1) for k in constants);assert ir_error<1e-11
                        scaled=scaled_ir(constants,A_IR);assert scaled['sigma2v']==constants['sigma2v']
                        gr=s.norm(alpha,Aw)*s.nw*(1+Aw*s.wiggle(alpha))
                        norm_errors.append(abs(float(s.weights@CubicSpline(s.k,gr,bc_type='natural')(s.q))/s.reference_integral-1))
                        assert norm_errors[-1]<2e-13
                        direct=SimpleNamespace(kfunctions=actual['full'],kfunctions_nw=actual['nw'],linear=raw['linear'],f0=f0)
                        check=dict(max_loop_error_over_PL=error,max_growth_relative_change=growth,max_displacement_relative_error=ir_error,multipoles={},angular={},quadrature_16_32={})
                        model=emulator.model(m,(alpha,Aw,A_IR),True)
                        for h in HALOS:
                            v=f['metrics'][h][m];b=v['biases'];nu=v['nuisance']
                            np.testing.assert_allclose(b['bs2'],-4*(b['b1']-1)/7,atol=2e-15)
                            np.testing.assert_allclose(b['b3nl'],32*(b['b1']-1)/315,atol=2e-15)
                            theta=np.linalg.solve(core.TRANSFORM,np.array([nu[key] for key in core.NAMES]))
                            pred=core.spectrum(model,b['b1'],b['b2'],theta)[::15]
                            independent=paper.reconstruct(direct,{**b,**nu},rate='fk',constants=integral,ir_scale=A_IR)[0]
                            err=float(np.max(abs(pred[:,1:]-independent[:,1:])[mask]/actual['full'][mask,27,None]));assert err<2e-6,err
                            high=paper.reconstruct(direct,{**b,**nu},rate='fk',constants=integral,ir_scale=A_IR,angular_mu=quad_mu)[0][:,1:]
                            projected=np.column_stack([np.sum(high*(quad_w*eval_legendre(ell,quad_mu))[None,:],axis=1)*(2*ell+1)/2 for ell in (0,2,4)])
                            qe=float(np.max(abs(projected-independent[:,1:])[mask]/actual['full'][mask,27,None]));assert qe<1e-6,qe
                            mu=model['mu'];bvec=core.monomials(b['b1'],b['b2'])
                            ang=model['angular_base_fk']@bvec+model['angular_eft_fk']@theta[:3]
                            ang+=theta[3]*(model['angular_nlo_fk']@np.array([1.,b['b1'],b['b1']**2]))+theta[4]
                            indep=paper.reconstruct(direct,{**b,**nu},rate='fk',constants=integral,ir_scale=A_IR,angular_mu=mu)[0][:,1:]
                            ae=float(np.max(abs(ang[::15]-indep)[mask]/actual['full'][mask,27,None]));assert ae<3e-6,ae
                            check['multipoles'][h]=err;check['angular'][h]=ae;check['quadrature_16_32'][h]=qe
                        result['checks']['/'.join((sharing,case,policy,m))]=check
    result.update(max_loop_error_over_PL=max(c['max_loop_error_over_PL'] for c in result['checks'].values()),
        max_multipole_error_over_PL=max(v for c in result['checks'].values() for v in c['multipoles'].values()),
        max_angular_error_over_PL=max(v for c in result['checks'].values() for v in c['angular'].values()),
        max_quadrature_16_32_error_over_PL=max(v for c in result['checks'].values() for v in c['quadrature_16_32'].values()),max_sigma8_variance_relative_error=max(norm_errors))
    (out/'validation.json').write_text(json.dumps(core.plain(result),indent=2)+'\n');shutil.copy2(__file__,out/'script_at_validation.py')
    print('Direct validation:',result['max_multipole_error_over_PL'],'multipoles/PL;',result['max_angular_error_over_PL'],'angular/PL',flush=True)


def plot_results(args,core,paper,emulator,prior,metadata,out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    data=json.loads((out/'fit_results.json').read_text());rows=paper.read_rows(args.common_directory/'published/figure6_absolute.csv')
    residuals=[];metrics=[];parameters=[];q=np.linspace(.04,.17,65)
    colors={'F6':'#2166ac','Symmetron':'#d6604d'};labels={'F6':'F6','Symmetron':'Fast Symmetron'}
    for sharing,cases in data['fits'].items():
        for case in ('separate_bao',*CASES):
            policies=prior['fits'][sharing] if case=='separate_bao' else cases[case]
            for policy,f in policies.items():
                for h in HALOS:
                    for m in MODELS:
                        v=f['metrics'][h][m];sp={'ir_amplitude':1.,**f['spectral'][m]}
                        parameters.append(dict(sharing=sharing,case=case,policy=policy,halo=h,model=m,**sp,**v['biases'],**v['nuisance']))
                        path=args.separate_bao_directory/'fits'/sharing/policy/h/f'{m}.txt' if case=='separate_bao' else out/'fits'/sharing/case/policy/h/f'{m}.txt'
                        t=np.loadtxt(path)
                        for ell in (0,2):
                            x,y=paper.reference_curve(rows,h,core.REF[m],ell);ref=np.interp(q,x,y)
                            pred=q*np.interp(q,t[:,0],t[:,ell//2+1]);pct=100*(pred/ref-1)
                            np.testing.assert_allclose(np.sqrt(np.mean(pct*pct)),v['P'+str(ell)]['rms_percent'],rtol=2e-12)
                            metrics.append(dict(sharing=sharing,case=case,policy=policy,halo=h,model=m,ell=ell,**v['P'+str(ell)],loss_all=f['loss']))
                            residuals.extend(dict(sharing=sharing,case=case,policy=policy,halo=h,model=m,ell=ell,k=k,paper_kP=y,predicted_kP=p,residual_percent=r) for k,y,p,r in zip(q,ref,pred,pct))
    for filename,table in (('parameters.csv',parameters),('metrics.csv',metrics),('residuals.csv',residuals)):
        with (out/filename).open('w',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=list(table[0]));writer.writeheader();writer.writerows(table)
    policy=POLICIES[1]
    for sharing,suffix,policy in [(s,n,p) for s,n in zip(SHARING,('separate','shared')) for p in POLICIES]:
        fig,axes=plt.subplots(2,2,figsize=(11.8,7.3),sharex=True)
        fig.subplots_adjust(top=.75,bottom=.125,left=.08,right=.98,hspace=.16,wspace=.16)
        best=data['fits'][sharing]['joint_bao'][policy]
        for j,h in enumerate(HALOS):
            for i,ell in enumerate((0,2)):
                ax=axes[i,j];ax.axhline(0,color='.25',lw=.8)
                for m in MODELS:
                    for case,style in (('separate_bao','--'),('fixed_bao',':'),('joint_bao','-')):
                        r=[r for r in residuals if r['sharing']==sharing and r['case']==case and r['policy']==policy and r['halo']==h and r['model']==m and r['ell']==ell]
                        ax.plot(q,[r['residual_percent'] for r in r],style,color=colors[m],lw=1.8)
                ax.grid(alpha=.2);ax.set_xlim(.04,.17);ax.set_ylabel(r'$100(P_%d/P_{%d,\rm paper}-1)$ [%%]'%(ell,ell))
                if i==0:ax.set_title('Halo bin '+h[-1],fontsize=11)
                else:ax.set_xlabel(r'$k\ [h\,{\rm Mpc}^{-1}]$')
        handles=[Line2D([],[],color=colors[m],label=labels[m],lw=2) for m in MODELS]
        handles.extend([Line2D([],[],color='.3',ls=ls,label=label) for ls,label in (('--','Separate BAO, standard IR'),(':','Free IR, BAO held fixed'),('-','Free IR and BAO refitted'))])
        fig.legend(handles=handles,loc='upper center',bbox_to_anchor=(.5,.94),ncol=3,frameon=False,fontsize=9.2)
        title='Separate EFT and shot noise' if sharing==SHARING[0] else 'EFT and shot noise shared per halo bin'
        fig.suptitle(r'$\Omega_m=0.281$, $z=0.5$: '+title,fontsize=13,y=.991)
        for i,m in enumerate(MODELS):
            sp=best['spectral'][m]
            fig.text(.5,.83-i*.032,rf'{labels[m]} joint fit: $A_{{\rm IR}}={sp["ir_amplitude"]:.4f}$, $\alpha_{{\rm BAO}}={sp["alpha_bao"]:.5f}$, $A_w={sp["wiggle_amplitude"]:.4f}$',ha='center',fontsize=10,color=colors[m])
        note='One IR amplitude per model across both bins; fixed gravity and co-evolution; signed shot noise; nonnegative angular power on the fit grid.'
        if policy==POLICIES[0]:note='Unrestricted signed-shot fits: the low P0/P2 residuals are accompanied by negative total angular power within the fit range.'
        fig.text(.08,.036,note,fontsize=8.4)
        fig.text(.08,.012,'Reference: arXiv:2506.09304v3, Fig. 6 (CC BY 4.0), digitized curves with correlated raster-reading errors.',fontsize=8.4)
        tail='_unrestricted' if policy==POLICIES[0] else ''
        for ext in ('png','svg'):fig.savefig(out/f'residuals_vs_separate_bao_{suffix}{tail}.{ext}',dpi=180)
        plt.close(fig)
    policy=POLICIES[1]
    fig,axes=plt.subplots(2,2,figsize=(10.8,6.8),sharex=True,sharey=True)
    fig.subplots_adjust(top=.84,bottom=.14,left=.08,right=.98,hspace=.16,wspace=.13)
    k=np.linspace(.04,.17,200)
    for j,m in enumerate(MODELS):
        for i,mu in enumerate((0.,1.)):
            ax=axes[i,j]
            for case,style in (('separate_bao','--'),('fixed_bao',':'),('joint_bao','-')):
                f=prior['fits'][SHARING[0]][policy] if case=='separate_bao' else data['fits'][SHARING[0]][case][policy]
                sp={'ir_amplitude':1.,**f['spectral'][m]};full,nw,linear,f0,c=emulator.tables(m,sp['alpha_bao'],sp['wiggle_amplitude'])
                fk=np.interp(k,linear[:,0],linear[:,2]);S=(1+mu*mu*fk*(2+fk))*c['Sigma2']+mu*mu*fk*fk*(mu*mu-1)*c['deltaSigma2']
                ax.plot(k,np.exp(-sp['ir_amplitude']*k*k*S),style,color=colors[m],lw=1.8,label=case)
            ax.grid(alpha=.2);ax.set_ylabel(r'$\exp[-A_{\rm IR} k^2\Sigma^2_{\rm tot}(\mu=%d)]$'%mu)
            if i==0:ax.set_title(labels[m])
            else:ax.set_xlabel(r'$k\ [h\,{\rm Mpc}^{-1}]$')
    handles=[Line2D([],[],color='.3',ls=s,label=l) for s,l in (('--','Separate BAO, standard IR'),(':','Free IR, BAO held fixed'),('-','Free IR and BAO refitted'))]
    fig.legend(handles=handles,loc='upper center',bbox_to_anchor=(.5,.98),ncol=3,frameon=False,fontsize=9)
    fig.text(.08,.04,'Gaussian factors only: the one-loop prediction also uses the same A_IR in its compensation term. The NLO velocity variance is unscaled.',fontsize=8.2)
    for ext in ('png','svg'):fig.savefig(out/f'ir_damping_factors.{ext}',dpi=180)
    plt.close(fig)
    write_report(args,prior,data,out);shutil.copy2(__file__,out/'script_at_plot.py')


def write_report(args,prior,data,out):
    p=POLICIES[1];old=prior['fits'][SHARING[0]][p]
    lines=['Free IR damping at Omega_m=0.281, z=0.5','='*58,'',
        'One A_IR per gravity model shared across both halo bins, with biases/EFT/signed shot noise refitted.',
        'Sigma2 and deltaSigma2 -> A_IR times computed values in BOTH the exponential and Kaiser-weighted one-loop compensation.',
        'A_IR is a variance multiplier, not a displacement-length multiplier. A_IR=1 is standard IR, A_IR=0 is unresummed SPT.',
        'sigma2v in the D zero-lag subtraction and bias-dependent NLO counterterm is unchanged by A_IR. Native loop tables are unchanged at fixed BAO.',
        'Fixed-BAO control holds the previous model-specific alpha_BAO/A_w pairs; joint fit refits those pairs together with A_IR.',
        'Each pair is shared across its two halo bins; each modified input preserves the same reference GR sigma8(z=0).',
        'Fixed gravity: F6 |fR0|=1e-6; fast Symmetron beta0=1, m0=1 h/Mpc, a_ssb=.5; fixed growth boost, f(k), D(k).',
        'Omega_m=.281, Omega_b=.046, h=.697, n_s=.971, sigma8(0)=.848, z=.5; same audited regenerated CLASS seed.',
        'IR geometry: f(k), ell_IR=105 h^-1 Mpc, cutoff=.4 h/Mpc, angular GL16. A_IR multiplies the resulting variance, not the cutoff or ell_IR.',
        'b1,b2 vary per model/halo; bs2=-4(b1-1)/7 and b3nl=32(b1-1)/315 at every step.',
        'alpha0/2/4, ctilde and signed constant pshotp are free, with alpha0shot=1 and alpha2shot=0.',
        f'Search bounds: {data["IR_amplitude_bounds"]} for A_IR, .85<=alpha_BAO<=1.15, 0<=A_w<=3, b1>=1e-6; remaining nuisance parameters unbounded.',
        'Primary results constrain total angular power nonnegative on 129x129 nodes within the fit interval; unrestricted signed results are also saved.','',
        'Primary comparison (separate nuisances)','--------------------------------------',f'Separate BAO, standard IR: residual sum={old["loss"]:.8f}.']
    for case in CASES:
        f=data['fits'][SHARING[0]][case][p]
        lines.extend([f'{case}: residual sum={f["loss"]:.8f}, {100*(1-f["loss"]/old["loss"]):.4f}% lower than separate-BAO baseline; boundaries={f["boundary_parameters"]}.'])
        for m in MODELS:
            lines.append(f'  {m}: {f["spectral"][m]}.')
            for h in HALOS:
                a=old['metrics'][h][m];b=f['metrics'][h][m]
                lines.append(f'    {h}: P0 {a["P0"]["rms_percent"]:.7f} -> {b["P0"]["rms_percent"]:.7f}%; P2 {a["P2"]["rms_percent"]:.7f} -> {b["P2"]["rms_percent"]:.7f}%; max|P0/P2|={b["P0"]["max_absolute_percent"]:.5f}/{b["P2"]["max_absolute_percent"]:.5f}%.')
    joint=data['fits'][SHARING[0]]['joint_bao'][p]
    for ell in (0,2):
        improved=sum(joint['metrics'][h][m]['P'+str(ell)]['rms_percent']<old['metrics'][h][m]['P'+str(ell)]['rms_percent'] for h in HALOS for m in MODELS)
        lines.append(f'Joint fit: P{ell} RMS improves for {improved}/4 model/halo targets relative to separate BAO with standard IR.')
    lines+=['','Sharing and angular controls','----------------------------']
    for sharing,cases in data['fits'].items():
        for case,policies in cases.items():
            for policy,f in policies.items():
                baseline=prior['fits'][sharing][policy]
                lines.append(f'{sharing}, {case}, {policy}: sum={f["loss"]:.8f}, {100*(1-f["loss"]/baseline["loss"]):.4f}% below matched standard-IR baseline; min P/PL={f["angular_minimum_over_PL"]:.7g}, boundaries={f["boundary_parameters"]}.')
                lines.append(f'  Spectral/IR parameters={f["spectral"]}.')
    for case in CASES:
        separate=data['fits'][SHARING[0]][case][p]['loss'];shared=data['fits'][SHARING[1]][case][p]['loss']
        lines.append(f'{case}: sharing the five EFT/shot values between models raises the sum by {100*(shared/separate-1):.4f}%.')
    lines+=['','Interpretation and numerical checks','-----------------------------------',
        'The unrestricted signed-shot optima give negative total P(k,mu) in the fit range. Their lower P0/P2 residuals must be read alongside the nonnegative-angular-power controls.',
        'A_IR is a phenomenological resummation freedom, not a fitted gravity parameter or a correction to CLASS normalization.',
        'A lower-bound A_IR=0 result selects unresummed SPT within this test. Boundary optima are not estimates with symmetric confidence intervals.',
        'An upper-bound result or A_w boundary is explicitly flagged and requires a wider search/degeneracy interpretation.',
        'Data: digitized arXiv:2506.09304v3 Figure 6 (CC BY 4.0), P0/P2, .04<=k<=.17 h/Mpc, 65 uniform samples each, same pixel weights.',
        'Correlated raster reading errors make the residual sum descriptive, not a statistical chi-square. No confidence intervals/significance are inferred.',
        'Multistart searches find repeatable local optima but do not prove global optimality; improvements can redistribute individual multipole residuals.',
        f'Prior fit SHA256: {data["prior_fit_sha256"]}.',f'Max fit-Jacobian check error relative to max(1,|J|): {max(data["derivative_checks"].values()):.3e}.']
    if (out/'validation.json').exists():
        v=json.loads((out/'validation.json').read_text())
        lines.extend([f'Fresh native loops and independent RSD: max loop error/PL={v["max_loop_error_over_PL"]:.3e}, multipole error/PL={v["max_multipole_error_over_PL"]:.3e}, angular error/PL={v["max_angular_error_over_PL"]:.3e}.',
            f'Max multipole angular quadrature GL16/GL32 error/PL={v["max_quadrature_16_32_error_over_PL"]:.3e}.',
            f'Max reference GR sigma8 variance relative error={v["max_sigma8_variance_relative_error"]:.3e}; fixed growth and co-evolution pass.'])
    lines+=['','Files: fit_results.json, validation.json, parameters.csv, metrics.csv, residuals.csv, fits/ (k P0 P2 P4), source snapshots.',
        'Figures: residuals_vs_separate_bao_separate.png/.svg, residuals_vs_separate_bao_shared.png/.svg, *_unrestricted.png/.svg, ir_damping_factors.png/.svg.','']
    (out/'report.txt').write_text('\n'.join(lines))


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--separate-bao-directory',type=Path,default=PROJECT/'Output_Symmetron_BAO_separate_models_Om0281_z05')
    ap.add_argument('--output',type=Path,default=PROJECT/'Output_Symmetron_IR_damping_fits_Om0281_z05')
    ap.add_argument('--probe',type=Path,default=Path('/tmp/fkpt2-bao-loop-probe'))
    ap.add_argument('--backend-path',type=Path)
    ap.add_argument('--threads',type=int,default=4)
    ap.add_argument('--starts',type=int,default=16)
    ap.add_argument('--ir-max',type=float,default=10.)
    ap.add_argument('--stage',choices=('fit','validate','plot','all'),default='all')
    args=ap.parse_args();args.separate_bao_directory=args.separate_bao_directory.resolve();out=args.output.resolve()
    if args.separate_bao_directory==out or args.separate_bao_directory in out.parents or out in args.separate_bao_directory.parents:ap.error('Use separate non-nested directories')
    if args.starts<6 or args.threads<1 or not np.isfinite(args.ir_max) or args.ir_max<=1:ap.error('Require six or more starts, positive threads, finite ir-max>1')
    sys.path.insert(0,str(args.backend_path.resolve() if args.backend_path else PROJECT/'python'))
    fkpt2=importlib.import_module('fkpt2');core=importlib.import_module('refit_symmetron_biases')
    paper=importlib.import_module('reproduce_symmetron_paper');fixed=importlib.import_module('fit_symmetron_full_paper')
    prior=json.loads((args.separate_bao_directory/'fit_results.json').read_text());args.common_directory=Path(prior['common_directory'])
    metadata=json.loads((args.common_directory/'preparation.json').read_text());source=Path(metadata['source'])
    record=json.loads((source/'comparison.json').read_text())
    assert metadata['cosmology']['Om']==.281 and record['cosmology']['Om']==.281
    assert core.digest(args.common_directory/'fit_results.json')==prior['common_fit_sha256']
    assert core.digest(args.common_directory/'preparation.json')==prior['common_preparation_sha256']
    assert core.digest(source/'comparison.json')==metadata['source_metadata_sha256']
    assert core.digest(record['input'])==metadata['input_sha256']==record['input_sha256']
    for m in MODELS:
        assert core.digest(args.common_directory/'grid'/f'{m}.npz')==metadata['models'][m]['grid_sha256']
        assert bool(np.load(args.common_directory/'grid'/f'{m}.npz')['unsubtracted_D'])
    spectrum=bao.Spectrum(source,record,paper);emulator=DampingEmulator(args.common_directory,spectrum,core,paper,fixed)
    if args.stage in ('fit','all'):fit_all(args,core,paper,emulator,prior,metadata,out)
    if args.stage in ('validate','all'):validate(args,core,paper,record,emulator,metadata,out)
    if args.stage in ('plot','all'):plot_results(args,core,paper,emulator,prior,metadata,out)
    print('Saved free IR damping fits to',out,flush=True)


if __name__=='__main__':main()

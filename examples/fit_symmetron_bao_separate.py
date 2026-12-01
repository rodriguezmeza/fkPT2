#!/usr/bin/env python3
"""Separate input-BAO pairs for F6 and fast Symmetron, with fixed gravity.

Each model has one dilation and wiggle amplitude shared across its two halo
bins. Reuse the validated common-BAO loop grid, normalization, IR settings,
raster targets and signed-shot free-bias convention. Preserve the original
common fits and compare both nuisance-sharing policies on identical targets.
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
from scipy.stats import qmc

import fit_symmetron_bao as bao

PROJECT=bao.PROJECT
MODELS=bao.MODELS
HALOS=bao.HALOS
POLICIES=('unrestricted_signed','nonnegative_power_signed')
SHARING=('separate_nuisance','shared_nuisance_per_halo')


class ModelEmulator(bao.Emulator):
    """Cache each model independently so a BAO derivative changes one model."""
    def __init__(self,*args):
        super().__init__(*args);self.model_cache=OrderedDict()

    def model(self,name,pair,angular=True):
        alpha,A=map(float,pair);key=(name,alpha,A,bool(angular))
        if key not in self.model_cache:
            self.model_cache[key]=bao.fast_template(self.core,*self.tables(name,alpha,A),with_angular=angular)
            while len(self.model_cache)>24:self.model_cache.popitem(last=False)
        self.model_cache.move_to_end(key)
        return self.model_cache[key]


class SeparateBAO(bao.Joint):
    """Four spectral parameters, with the same local bias/EFT Jacobians."""
    def __init__(self,emulator,core,paper,rows,shared):
        self.e=emulator;self.core=core;self.choice='separate_bao';self.shared=shared
        self.free=[0,1]*len(MODELS);self.nspec=len(self.free)
        self.specs=[(h,MODELS) for h in HALOS] if shared else [(h,(m,)) for h in HALOS for m in MODELS]
        base={m:emulator.model(m,(1.,1.)) for m in MODELS}
        self.refs={(h,m):core.data_case(paper,m,base[m],rows,h,.04,.17,65) for h in HALOS for m in MODELS}
        self.offsets=[];self.active=[];low=[];high=[];start=self.nspec
        for h,names in self.specs:
            p=core.Problem([self.refs[h,m] for m in names],nonnegative_shot=False)
            self.offsets.append(slice(start,start+p.size));start+=p.size
            self.active.append([x.copy() for x in p.active]);low.extend(p.lower);high.extend(p.upper)
        lower=[bound for m in MODELS for bound in (emulator.grids[m]['nodes'][0],0.)]
        upper=[bound for m in MODELS for bound in (emulator.grids[m]['nodes'][-1],3.)]
        self.lower=np.r_[lower,low];self.upper=np.r_[upper,high];self.size=start;self.cache=OrderedDict()
        ps=self.states(np.ones(self.nspec),False)
        self.y=np.concatenate([p.y for p in ps]);self.error=np.concatenate([p.error for p in ps])

    def spectral(self,z):
        return {m:(float(z[2*i]),float(z[2*i+1])) for i,m in enumerate(MODELS)}

    def states(self,z,angular):
        pairs=self.spectral(z);key=tuple(x for m in MODELS for x in pairs[m])+(bool(angular),)
        if key in self.cache:self.cache.move_to_end(key);return self.cache[key]
        models={m:self.e.model(m,pairs[m],angular) for m in MODELS}
        cases={(h,m):bao.case_from_model(self.core,models[m],self.refs[h,m],angular) for h in HALOS for m in MODELS}
        problems=[]
        for i,(h,names) in enumerate(self.specs):
            p=self.core.Problem([cases[h,m] for m in names],nonnegative_shot=False)
            p.active=[x.copy() for x in self.active[i]];problems.append(p)
        self.cache[key]=problems
        while len(self.cache)>12:self.cache.popitem(last=False)
        return problems

    def initial(self,pairs,blocks,jitter=0,positive=False):
        z=np.zeros(self.size);z[:self.nspec]=[x for m in MODELS for x in pairs[m]]
        for p,sl,block in zip(self.states(z,positive),self.offsets,blocks):
            bs=np.asarray(block)[:2*p.n].copy()
            if jitter:bs[::2]*=1.03;bs[1::2]=jitter
            z[sl]=p.conditional(bs,positive=positive)
        return z

    def embed_common(self,fit):
        """The old common solution is an exact nested point, including EFT."""
        old=np.asarray(fit['z']);assert old.size+2==self.size
        return np.r_[old[:2],old[:2],old[2:]]

    def describe(self,fit):
        z=np.asarray(fit['z']);pairs=self.spectral(z);groups={};metrics={h:{} for h in HALOS}
        for (h,names),p,sl in zip(self.specs,self.states(z,True),self.offsets):
            f=self.core.metrics(p,dict(z=z[sl],loss=float(np.sum(p.residual(z[sl])**2))))
            groups[h+'/'+','.join(names)]=f
            for m,v in f['metrics'].items():metrics[h][m]={**v,'nuisance':f['nuisance']}
        spectral={m:dict(alpha_bao=pairs[m][0],wiggle_amplitude=pairs[m][1],normalization=self.e.spectrum.norm(*pairs[m])) for m in MODELS}
        return {**fit,'spectral':spectral,'loss':float(np.sum(self.residual(z)**2)),
            'groups':groups,'metrics':metrics,'angular_minimum_over_PL':min(g['angular_minimum_over_PL'] for g in groups.values()),
            'boundary_parameters':[str(i) for i in range(self.nspec) if min(z[i]-self.lower[i],self.upper[i]-z[i])<1e-4]}


def fit_split(joint,common,count):
    blocks=[np.asarray(g['z']) for g in common['nonnegative_power_signed']['groups'].values()]
    c=common['nonnegative_power_signed']['spectral'];pair=(c['alpha_bao'],c['wiggle_amplitude'])
    seeds=[joint.embed_common(common[p]) for p in POLICIES]
    pairs=[(pair,pair),((1.01,.95),(1.06,.75)),((1.06,.75),(1.01,.95)),((.97,.7),(1.07,1.3)),
        ((1.07,1.3),(.97,.7)),((.94,1.3),(1.06,1.3)),((1.06,1.3),(.94,1.3)),((1.,.3),(1.,.3))]
    for i,p in enumerate(pairs):
        seeds.append(joint.initial(dict(zip(MODELS,p)),blocks,jitter=0 if i<5 else (-2 if i%2 else 2)))
    for row in qmc.Sobol(4,scramble=True,seed=2801).random_base2(5):
        if len(seeds)>=count:break
        x=joint.lower[:4]+row*(joint.upper[:4]-joint.lower[:4])
        seeds.append(joint.initial({m:x[2*i:2*i+2] for i,m in enumerate(MODELS)},blocks))
    found=[]
    for i,z in enumerate(seeds[:count]):
        sol=least_squares(joint.residual,z,jac=joint.jacobian,bounds=(joint.lower,joint.upper),x_scale='jac',
            ftol=2e-10,xtol=2e-10,gtol=2e-7,max_nfev=650)
        found.append(dict(z=sol.x,loss=float(np.sum(joint.residual(sol.x)**2)),success=bool(sol.success),message=sol.message,
            evaluations=sol.nfev,optimality=float(sol.optimality),start=i))
        print('LS',joint.shared,i+1,'loss',found[-1]['loss'],'BAO',joint.spectral(sol.x),flush=True)
    good=[f for f in found if f['success']];assert good
    un={**min(good,key=lambda f:f['loss']),'multistart':found}
    # Include the exact feasible common solution as a control and start.
    starts=sorted(good,key=lambda f:f['loss'])[:5]+[dict(z=joint.embed_common(common['nonnegative_power_signed']))]
    candidates=[]
    for i,seed in enumerate(starts):
        pairs=joint.spectral(seed['z']);bs=[np.asarray(seed['z'][sl]) for sl in joint.offsets]
        z=joint.initial(pairs,bs,positive=True)
        for refinement in range(8):
            sol=minimize(lambda x:float(np.sum(joint.residual(x)**2)/(2*len(joint.y))),z,
                jac=lambda x:joint.jacobian(x).T@joint.residual(x)/len(joint.y),method='SLSQP',
                bounds=list(zip(joint.lower,joint.upper)),constraints=dict(type='ineq',fun=joint.angular,jac=joint.angular_jac),
                options=dict(ftol=2e-9,maxiter=650))
            z=sol.x;added,minimum=joint.refine(z)
            if not added:break
        if minimum>=-2e-7:
            candidates.append(dict(z=z.copy(),loss=float(np.sum(joint.residual(z)**2)),success=bool(sol.success),message=sol.message,
                angular_minimum_over_PL=minimum,iterations=sol.nit,refinement=refinement,start=i))
        print('Positive',joint.shared,i+1,'success',sol.success,'loss',float(np.sum(joint.residual(z)**2)),'BAO',joint.spectral(z),flush=True)
    good=[f for f in candidates if f['success']];assert good
    pos={**min(good,key=lambda f:f['loss']),'multistart':candidates}
    return {p:joint.describe(f) for p,f in zip(POLICIES,(un,pos))}


def fit_all(args,core,paper,emulator,common,metadata,out):
    if (out/'fit_results.json').exists():raise RuntimeError('Completed fits exist; use validate/plot or a new output')
    rows=paper.read_rows(args.common_directory/'published/figure6_absolute.csv')
    data=dict(common_directory=str(args.common_directory),common_fit_sha256=core.digest(args.common_directory/'fit_results.json'),
        common_preparation_sha256=core.digest(args.common_directory/'preparation.json'),source_sha256=core.digest(__file__),
        loop_builder_sha256=core.digest(bao.__file__),fits={},nested_checks={},derivative_checks={},starts=args.starts,
        fit_range=[.04,.17],samples_per_multipole=65,cosmology=metadata['cosmology'],gravity=metadata['gravity'],IR=metadata['IR'],
        spectral_definition=metadata['definition'],normalization=metadata['normalization'],
        BAO_sharing='Separate alpha_BAO and A_w per gravity model; each pair shared across both halo bins',
        nuisance_sharing='Separate per model/halo (primary); shared five EFT/shot per halo (control); independent biases throughout',
        nonlinear_global_optimality_proven=False)
    out.mkdir(parents=True,exist_ok=True)
    for sharing in SHARING:
        joint=SeparateBAO(emulator,core,paper,rows,sharing==SHARING[1])
        controls=common['fits'][sharing]['both']
        # Independent parameter routing must reproduce the nested common model.
        data['nested_checks'][sharing]={}
        for p,f in controls.items():
            loss=float(np.sum(joint.residual(joint.embed_common(f))**2))
            rel=abs(loss/f['loss']-1);assert rel<2e-12,(sharing,p,rel)
            data['nested_checks'][sharing][p]=rel
        result=fit_split(joint,controls,args.starts)
        for p,f in result.items():
            assert f['loss']<=controls[p]['loss']+1e-3
            data['derivative_checks'][sharing+'/'+p]=bao.derivative_check(joint,f['z'])
            for m in MODELS:
                sp=f['spectral'][m];model=emulator.model(m,(sp['alpha_bao'],sp['wiggle_amplitude']),False)
                for h in HALOS:
                    v=f['metrics'][h][m];b=v['biases'];nu=v['nuisance']
                    theta=np.linalg.solve(core.TRANSFORM,np.array([nu[key] for key in core.NAMES]))
                    table=core.spectrum(model,b['b1'],b['b2'],theta)
                    folder=out/'fits'/sharing/p/h;folder.mkdir(parents=True,exist_ok=True)
                    np.savetxt(folder/f'{m}.txt',table,header='k P0 P2 P4',fmt='%.15e')
        data['fits'][sharing]=result
        (out/'fit_checkpoint.json').write_text(json.dumps(core.plain(data),indent=2)+'\n')
        print('Finished',sharing,'BAO',result[POLICIES[1]]['spectral'],'loss',result[POLICIES[1]]['loss'],flush=True)
    (out/'fit_results.json').write_text(json.dumps(core.plain(data),indent=2)+'\n')
    shutil.copy2(__file__,out/'script_at_fit.py');shutil.copy2(bao.__file__,out/'common_builder_at_fit.py')


def validate(args,core,paper,record,emulator,metadata,out):
    data=json.loads((out/'fit_results.json').read_text());s=emulator.spectrum
    assert data['common_fit_sha256']==core.digest(args.common_directory/'fit_results.json')
    assert data['source_sha256']==core.digest(out/'script_at_fit.py')
    result=dict(fit_sha256=core.digest(out/'fit_results.json'),script_sha256=core.digest(__file__),checks={},routing_checks={},
        max_jacobian_error=max(data['derivative_checks'].values()),common_embedding_errors=data['nested_checks'])
    rows=paper.read_rows(args.common_directory/'published/figure6_absolute.csv')
    for sharing,policies in data['fits'].items():
        joint=SeparateBAO(emulator,core,paper,rows,sharing==SHARING[1])
        z=np.asarray(policies[POLICIES[1]]['z']);start=0;indices={m:[] for m in MODELS}
        for problem in joint.states(z,False):
            for case in problem.cases:
                n=len(case['y']);indices[case['name']].extend(range(start,start+n));start+=n
        J=joint.jac(z)
        for i,m in enumerate(MODELS):
            other=MODELS[1-i];cross=float(np.max(abs(J[np.ix_(indices[other],[2*i,2*i+1])])));assert cross==0.
            assert np.max(abs(J[np.ix_(indices[m],[2*i,2*i+1])]))>1.
            result['routing_checks'][sharing+'/'+m]=cross
    norm_errors=[]
    with tempfile.TemporaryDirectory(prefix='fkpt2-bao-model-check-') as temp:
        for sharing,policies in data['fits'].items():
            for policy,f in policies.items():
                assert f['success']
                if policy==POLICIES[1]:assert f['angular_minimum_over_PL']>=-2e-7
                for m in MODELS:
                    sp=f['spectral'][m];alpha,A=sp['alpha_bao'],sp['wiggle_amplitude']
                    full,nw=s.powers(m,alpha,A)
                    native=bao.probe(args,record,m,(s.k,full),(s.k,nw),Path(temp),nk=21)
                    ef,en,linear,f0,const=emulator.tables(m,alpha,A)
                    actual={key:bao.change_zero_lag(native[key],native['meta'][1],const['sigma2v'],f0) for key in ('full','nw')}
                    mask=(ef[::15,0]>=.04)&(ef[::15,0]<=.17)
                    error=max(float(np.max(abs(pred[::15,1:28]-actual[key][:,1:28])[mask]/actual[key][mask,27,None]))
                        for key,pred in (('full',ef),('nw',en)))
                    assert error<2e-7,error
                    np.testing.assert_allclose(native['linear'][:,1],full,rtol=3e-14)
                    np.testing.assert_allclose(native['linear'][:,4],nw,rtol=3e-14)
                    growth=float(np.max(abs(native['linear'][:,2:4]/s.linears[m][:,2:4]-1)));assert growth<4e-14
                    integrals=paper.sigma_constants(SimpleNamespace(linear=native['linear'],f0=f0),bao=105.)
                    integral_error=max(abs(integrals[k]/const[k]-1) for k in const);assert integral_error<1e-11
                    gr=s.norm(alpha,A)*s.nw*(1+A*s.wiggle(alpha))
                    norm_errors.append(abs(float(s.weights@CubicSpline(s.k,gr,bc_type='natural')(s.q))/s.reference_integral-1))
                    np.testing.assert_allclose(norm_errors[-1],0.,atol=2e-13)
                    direct=SimpleNamespace(kfunctions=actual['full'],kfunctions_nw=actual['nw'],linear=native['linear'],f0=f0)
                    check=dict(max_loop_error_over_PL=error,max_growth_relative_change=growth,max_displacement_integral_relative_error=integral_error,multipoles={})
                    for h in HALOS:
                        v=f['metrics'][h][m];b=v['biases'];nu=v['nuisance']
                        np.testing.assert_allclose(b['bs2'],-4*(b['b1']-1)/7,atol=2e-15)
                        np.testing.assert_allclose(b['b3nl'],32*(b['b1']-1)/315,atol=2e-15)
                        theta=np.linalg.solve(core.TRANSFORM,np.array([nu[key] for key in core.NAMES]))
                        expected=core.spectrum(emulator.model(m,(alpha,A),False),b['b1'],b['b2'],theta)[::15]
                        fresh=paper.reconstruct(direct,{**b,**nu},rate='fk',constants=integrals)[0]
                        err=float(np.max(abs(expected[:,1:]-fresh[:,1:])[mask]/actual['full'][mask,27,None]))
                        assert err<2e-6,err
                        check['multipoles'][h]=err
                    result['checks']['/'.join((sharing,policy,m))]=check
    result.update(max_loop_error_over_PL=max(c['max_loop_error_over_PL'] for c in result['checks'].values()),
        max_multipole_error_over_PL=max(e for c in result['checks'].values() for e in c['multipoles'].values()),
        max_sigma8_variance_relative_error=max(norm_errors))
    (out/'validation.json').write_text(json.dumps(core.plain(result),indent=2)+'\n');shutil.copy2(__file__,out/'script_at_validation.py')
    print('Direct checks:',result['max_loop_error_over_PL'],'loops/PL;',result['max_multipole_error_over_PL'],'multipoles/PL',flush=True)


def plot_results(args,core,paper,emulator,common,metadata,out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    data=json.loads((out/'fit_results.json').read_text());rows=paper.read_rows(args.common_directory/'published/figure6_absolute.csv')
    colors={'F6':'#2166ac','Symmetron':'#d6604d'};labels={'F6':'F6','Symmetron':'Fast Symmetron'}
    residuals=[];parameters=[];metrics=[];q=np.linspace(.04,.17,65)
    for sharing,policies in data['fits'].items():
        for policy,f in policies.items():
            for case in ('original_bao','common_bao','separate_bao'):
                fit=f if case=='separate_bao' else common['fits'][sharing]['baseline' if case=='original_bao' else 'both'][policy]
                for h in HALOS:
                    for m in MODELS:
                        v=fit['metrics'][h][m];sp=fit['spectral'][m] if case=='separate_bao' else fit['spectral']
                        parameters.append(dict(sharing=sharing,policy=policy,case=case,halo=h,model=m,**sp,**v['biases'],**v['nuisance']))
                        path=out/'fits'/sharing/policy/h/f'{m}.txt' if case=='separate_bao' else args.common_directory/'fits'/sharing/('baseline' if case=='original_bao' else 'both')/policy/h/f'{m}.txt'
                        t=np.loadtxt(path)
                        for ell in (0,2):
                            x,y=paper.reference_curve(rows,h,core.REF[m],ell);ref=np.interp(q,x,y)
                            pred=q*np.interp(q,t[:,0],t[:,ell//2+1]);pct=100*(pred/ref-1)
                            np.testing.assert_allclose(np.sqrt(np.mean(pct*pct)),v['P'+str(ell)]['rms_percent'],rtol=1e-12)
                            metrics.append(dict(sharing=sharing,policy=policy,case=case,halo=h,model=m,ell=ell,**v['P'+str(ell)],loss_all=fit['loss']))
                            residuals.extend(dict(sharing=sharing,policy=policy,case=case,halo=h,model=m,ell=ell,k=k,paper_kP=y,predicted_kP=p,residual_percent=r) for k,y,p,r in zip(q,ref,pred,pct))
    for name,table in (('parameters.csv',parameters),('metrics.csv',metrics),('residuals.csv',residuals)):
        with (out/name).open('w',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=list(table[0]));writer.writeheader();writer.writerows(table)
    policy=POLICIES[1]
    for sharing,suffix in zip(SHARING,('separate','shared')):
        fig,axes=plt.subplots(2,2,figsize=(11.8,7.3),sharex=True)
        fig.subplots_adjust(top=.75,bottom=.125,left=.08,right=.98,hspace=.16,wspace=.16)
        best=data['fits'][sharing][policy]
        for j,h in enumerate(HALOS):
            for i,ell in enumerate((0,2)):
                ax=axes[i,j];ax.axhline(0,color='.25',lw=.8)
                for m in MODELS:
                    for case,style in (('common_bao','--'),('separate_bao','-')):
                        r=[r for r in residuals if r['sharing']==sharing and r['policy']==policy and r['case']==case and r['halo']==h and r['model']==m and r['ell']==ell]
                        ax.plot(q,[r['residual_percent'] for r in r],style,color=colors[m],lw=1.8)
                ax.grid(alpha=.2);ax.set_xlim(.04,.17)
                ax.set_ylabel(r'$100(P_%d/P_{%d,\rm paper}-1)$ [%%]'%(ell,ell))
                if i==0:ax.set_title('Halo bin '+h[-1],fontsize=11)
                else:ax.set_xlabel(r'$k\ [h\,{\rm Mpc}^{-1}]$')
        handles=[Line2D([],[],color=colors[m],label=labels[m],lw=2) for m in MODELS]
        handles.extend([Line2D([],[],color='.25',ls='--',label='Common BAO pair + nuisance refit'),Line2D([],[],color='.25',label='Separate BAO pairs + nuisance refit')])
        fig.legend(handles=handles,loc='upper center',bbox_to_anchor=(.5,.94),ncol=2,frameon=False,fontsize=9.5)
        title='Separate EFT and shot noise' if sharing==SHARING[0] else 'EFT and shot noise shared per halo bin'
        fig.suptitle(r'$\Omega_m=0.281$, $z=0.5$: '+title,fontsize=13,y=.991)
        for i,m in enumerate(MODELS):
            s=best['spectral'][m]
            fig.text(.5,.83-i*.032,rf'{labels[m]}: $\alpha_{{\rm BAO}}={s["alpha_bao"]:.5f}$, $A_w={s["wiggle_amplitude"]:.5f}$; one pair across both bins',ha='center',fontsize=10,color=colors[m])
        fig.text(.08,.036,'Fixed gravity, co-evolution, reference GR sigma8 and IR settings; signed constant shot noise; nonnegative angular power on the fit grid.',fontsize=8.4)
        fig.text(.08,.012,'Reference: arXiv:2506.09304v3, Fig. 6 (CC BY 4.0), digitized curves with correlated raster-reading errors.',fontsize=8.4)
        for ext in ('png','svg'):fig.savefig(out/f'residuals_vs_common_{suffix}.{ext}',dpi=180)
        plt.close(fig)
    # Visualize how far each model moves away from the same common seed.
    fig,axes=plt.subplots(1,2,figsize=(11.8,4.5));fig.subplots_adjust(top=.83,bottom=.2,left=.08,right=.98,wspace=.24)
    s=emulator.spectrum;k=np.linspace(.025,.23,1201);c=common['fits'][SHARING[0]]['both'][policy]['spectral']
    for ax,m in zip(axes,MODELS):
        sp=data['fits'][SHARING[0]][policy]['spectral'][m]
        ax.plot(k,100*c['wiggle_amplitude']*s.osp(k/c['alpha_bao']),ls='--',color='.3',label='Common BAO fit')
        ax.plot(k,100*sp['wiggle_amplitude']*s.osp(k/sp['alpha_bao']),color=colors[m],label='Separate BAO fit')
        ax.axhline(0,color='.6',lw=.7);ax.grid(alpha=.18);ax.set_title(labels[m]);ax.set_xlim(k[0],k[-1])
        ax.set_xlabel(r'$k\ [h\,{\rm Mpc}^{-1}]$');ax.set_ylabel(r'$100 A_w O_{\rm GR}(k/\alpha_{\rm BAO})$ [%]')
    fig.legend(*axes[0].get_legend_handles_labels(),loc='upper center',bbox_to_anchor=(.5,.94),ncol=2,frameon=False)
    fig.text(.08,.065,'Each model retains its fixed MG/GR growth boost. Separate input modifications preserve the same reference GR sigma8 individually.',fontsize=9)
    fig.text(.08,.02,'These phenomenological input-shape fits do not measure gravity-dependent primordial BAO scales.',fontsize=9)
    for ext in ('png','svg'):fig.savefig(out/f'input_bao_vs_common.{ext}',dpi=180)
    plt.close(fig)
    write_report(args,common,data,out);shutil.copy2(__file__,out/'script_at_plot.py')


def write_report(args,common,data,out):
    policy=POLICIES[1];primary=data['fits'][SHARING[0]][policy];old=common['fits'][SHARING[0]]['both'][policy]
    lines=['Separate model BAO pairs at Omega_m=0.281, z=0.5','='*58,'',
        f'Common-BAO residual sum {old["loss"]:.8f} -> separate-model BAO {primary["loss"]:.8f} ({100*(1-primary["loss"]/old["loss"]):.4f}% lower).',
        'Each gravity model has one alpha_BAO and A_w shared across its two halo bins; biases/EFT/shot noise are refitted.',
        'Input: P_GR,test=N P_GR,nw(k) [1+A_w O_GR(k/alpha_BAO)], O_GR=P_GR/P_GR,nw-1.',
        'alpha>1 shifts wiggle features to higher k. Each model-specific N preserves the same reference GR sigma8(z=0).',
        'Both full and smooth loops, the D zero-lag subtraction and NLO response are consistent with each modified input.',
        'Omega_m=.281, Omega_b=.046, h=.697, n_s=.971, sigma8(0)=.848, z=.5; same audited regenerated CLASS seed.',
        'Fixed F6 |fR0|=1e-6; fast Symmetron beta0=1, m0=1 h/Mpc, a_ssb=.5; original MG/GR boost, f(k) and D(k) unchanged.',
        'Fixed IR: f(k), Kaiser-weighted compensation, ell_IR=105 h^-1 Mpc, cutoff=.4 h/Mpc, angular GL16.',
        'b1,b2 vary per model/halo, bs2=-4(b1-1)/7, b3nl=32(b1-1)/315. Three EFT terms, bias-dependent ctilde and signed constant pshotp are free.',
        'alpha0shot=1, alpha2shot=0. No free overall spectrum amplitude; b1>=1e-6, .85<=alpha<=1.15, 0<=A_w<=3.',
        'Other fit parameters unbounded. Primary results impose nonnegative total angular power on 129x129 nodes over the fit interval; unrestricted signed results are retained.','',
        'BAO parameters and per-target RMS percent residuals','--------------------------------------------------',
        f'Common BAO: {old["spectral"]}.']
    for m in MODELS:
        lines.append(f'{m}: {primary["spectral"][m]}.')
        for h in HALOS:
            a=old['metrics'][h][m];b=primary['metrics'][h][m]
            lines.append(f'  {h}: P0 {a["P0"]["rms_percent"]:.7f} -> {b["P0"]["rms_percent"]:.7f}%; P2 {a["P2"]["rms_percent"]:.7f} -> {b["P2"]["rms_percent"]:.7f}%; max|P0/P2|={b["P0"]["max_absolute_percent"]:.5f}/{b["P2"]["max_absolute_percent"]:.5f}%.')
    lines+=['','Nuisance-sharing and angular controls','------------------------------------']
    for sharing,policies in data['fits'].items():
        for p,f in policies.items():
            c=common['fits'][sharing]['both'][p]
            lines.append(f'{sharing}, {p}: common sum={c["loss"]:.7f}; separate-model sum={f["loss"]:.7f}, {100*(1-f["loss"]/c["loss"]):.4f}% lower; min P(k,mu)/PL={f["angular_minimum_over_PL"]:.7g}; boundaries={f["boundary_parameters"]}.')
            lines.append(f'  BAO pairs={f["spectral"]}.')
    shared=data['fits'][SHARING[1]][policy]
    lines.append(f'Sharing EFT/shot with separate-model BAO raises the residual sum by {100*(shared["loss"]/primary["loss"]-1):.4f}% relative to separate nuisances.')
    lines+=['','Interpretation and reproducibility','----------------------------------',
        'This introduces two additional spectral parameters relative to the common-BAO fit, retaining one pair per gravity model across both halo bins.',
        'The same CLASS seed is deformed differently for each gravity model as a phenomenological test; this is not a prediction of different primordial BAO scales.',
        'Targets: digitized Figure 6 of arXiv:2506.09304v3 (CC BY 4.0), P0 and P2 over .04<=k<=.17 h/Mpc, 65 uniform samples each.',
        'The common and separate fits use identical pixel-scale weights. Raster errors are correlated: residual sums are not statistical chi-square values, and no confidence intervals are inferred.',
        'Multistart local optimization is not proof of global optimality. A lower joint objective can redistribute individual multipole errors.',
        'The prior 61-node stabilized native loop grid is reused, with fixed spline-interval velocity integration and validated amplitude polynomials. Production solver defaults are unchanged.',
        f'Common input directory: {args.common_directory}',
        f'Common fit SHA256: {data["common_fit_sha256"]}',
        f'Max nested common embedding relative error: {max(v for g in data["nested_checks"].values() for v in g.values()):.3e}.',
        f'Max fit-Jacobian error relative to max(1,|J|): {max(data["derivative_checks"].values()):.3e}.']
    if (out/'validation.json').exists():
        v=json.loads((out/'validation.json').read_text())
        lines.extend([f'Fresh native checks: max loop error/PL={v["max_loop_error_over_PL"]:.3e}, max multipole error/PL={v["max_multipole_error_over_PL"]:.3e}.',
            f'Max reference GR sigma8 variance relative error={v["max_sigma8_variance_relative_error"]:.3e}; growth and co-evolution checks pass.'])
    lines+=['','Files: parameters.csv, metrics.csv, residuals.csv, fit_results.json, validation.json, fits/ (k P0 P2 P4), source snapshots.',
        'Figures: residuals_vs_common_separate.png/.svg, residuals_vs_common_shared.png/.svg, input_bao_vs_common.png/.svg.','']
    (out/'report.txt').write_text('\n'.join(lines))


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--common-directory',type=Path,default=PROJECT/'Output_Symmetron_BAO_fits_Om0281_z05')
    ap.add_argument('--output',type=Path,default=PROJECT/'Output_Symmetron_BAO_separate_models_Om0281_z05')
    ap.add_argument('--probe',type=Path,default=Path('/tmp/fkpt2-bao-loop-probe'))
    ap.add_argument('--backend-path',type=Path)
    ap.add_argument('--threads',type=int,default=4)
    ap.add_argument('--starts',type=int,default=12)
    ap.add_argument('--stage',choices=('fit','validate','plot','all'),default='all')
    args=ap.parse_args();args.common_directory=args.common_directory.resolve();out=args.output.resolve()
    if args.common_directory==out or args.common_directory in out.parents or out in args.common_directory.parents:ap.error('Use separate non-nested input/output directories')
    if args.starts<6 or args.threads<1:ap.error('Require at least six starts and positive threads')
    sys.path.insert(0,str(args.backend_path.resolve() if args.backend_path else PROJECT/'python'))
    fkpt2=importlib.import_module('fkpt2');core=importlib.import_module('refit_symmetron_biases')
    paper=importlib.import_module('reproduce_symmetron_paper');fixedfit=importlib.import_module('fit_symmetron_full_paper')
    metadata=json.loads((args.common_directory/'preparation.json').read_text());source=Path(metadata['source'])
    common=json.loads((args.common_directory/'fit_results.json').read_text());record=json.loads((source/'comparison.json').read_text())
    assert metadata['cosmology']['Om']==.281 and record['cosmology']['Om']==.281
    assert core.digest(source/'comparison.json')==metadata['source_metadata_sha256']
    assert core.digest(record['input'])==metadata['input_sha256']==record['input_sha256']
    assert core.digest(args.common_directory/'preparation.json')==common['preparation_sha256']
    for m in MODELS:
        assert core.digest(args.common_directory/'grid'/f'{m}.npz')==metadata['models'][m]['grid_sha256']
        assert bool(np.load(args.common_directory/'grid'/f'{m}.npz')['unsubtracted_D'])
    spectrum=bao.Spectrum(source,record,paper);emulator=ModelEmulator(args.common_directory,spectrum,core,paper,fixedfit)
    if args.stage in ('fit','all'):fit_all(args,core,paper,emulator,common,metadata,out)
    if args.stage in ('validate','all'):validate(args,core,paper,record,emulator,metadata,out)
    if args.stage in ('plot','all'):plot_results(args,core,paper,emulator,common,metadata,out)
    print('Saved separate-model BAO tests to',out,flush=True)


if __name__=='__main__':main()

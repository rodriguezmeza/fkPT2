#!/usr/bin/env python3
"""Free Gaussian FoG dispersion with nonnegative total angular power.

P_s(k,mu)=exp[-k^2 mu^2 q_FoG] P_clustering,IR(k,mu)+Pshot,
q_FoG=sigma_FoG^2 in (Mpc/h)^2. Fit q>=0 to avoid a zero derivative at
sigma=0. One dispersion per gravity model is shared across its halo bins.
Gravity, co-evolution and standard IR remain fixed. Compare held and
refitted separate BAO pairs, reusing the validated native loop grid.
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
from scipy.optimize import minimize
from scipy.special import eval_legendre
from scipy.stats import qmc

import fit_symmetron_bao as bao
import fit_symmetron_bao_separate as split
import fit_symmetron_ir_damping as ir

PROJECT=bao.PROJECT
MODELS=bao.MODELS
HALOS=bao.HALOS
SHARING=split.SHARING
CASES=ir.CASES
POLICY='nonnegative_power_signed'


class FoGEmulator(ir.DampingEmulator):
    def model(self,name,parameters,angular=True):
        alpha,Aw,q=map(float,parameters);key=(name,alpha,Aw,q,bool(angular))
        if key not in self.model_cache:
            tablekey=(name,alpha,Aw)
            if tablekey not in self.table_cache:
                self.table_cache[tablekey]=self.tables(name,alpha,Aw)
                while len(self.table_cache)>24:self.table_cache.popitem(last=False)
            self.table_cache.move_to_end(tablekey)
            full,nw,linear,f0,c=self.table_cache[tablekey]
            self.model_cache[key]=bao.fast_template(self.core,full,nw,linear,f0,c,with_angular=angular,fog_variance=q)
            while len(self.model_cache)>32:self.model_cache.popitem(last=False)
        self.model_cache.move_to_end(key)
        return self.model_cache[key]


class FoG(ir.IRDamping):
    def __init__(self,emulator,core,paper,rows,shared,choice,prior,qmax):
        super().__init__(emulator,core,paper,rows,shared,choice,prior,qmax,default_amplitude=0.)

    def embed_prior(self,fit):
        parameters={m:(fit['spectral'][m]['alpha_bao'],fit['spectral'][m]['wiggle_amplitude'],0.) for m in MODELS}
        return np.r_[[parameters[m][i] for m,i in self.coordinates],np.asarray(fit['z'])[4:]]

    def embed_fixed(self,fit):
        parameters={m:(fit['spectral'][m]['alpha_bao'],fit['spectral'][m]['wiggle_amplitude'],fit['spectral'][m]['fog_variance']) for m in MODELS}
        return np.r_[[parameters[m][i] for m,i in self.coordinates],np.asarray(fit['z'])[2:]]

    def describe(self,fit):
        result=super().describe(fit)
        for sp in result['spectral'].values():
            q=sp.pop('ir_amplitude');sp['fog_variance']=q;sp['sigma_fog']=float(np.sqrt(q))
        result['boundary_parameters']={k.replace('ir_amplitude','fog_variance'):v for k,v in result['boundary_parameters'].items()}
        return result


def fit_positive(joint,prior,count,previous=None):
    blocks=[np.asarray(g['z']) for g in prior['groups'].values()]
    seeds=[joint.embed_prior(prior)];seed_failures=[]
    if previous:seeds.insert(0,joint.embed_fixed(previous))
    dispersions=[(.5,.5),(1.,1.),(2.,2.),(3.,3.),(5.,5.),(8.,8.),(12.,12.),(18.,18.),(1.,4.),(4.,1.),(0.,4.),(4.,0.)]
    for i,sigmas in enumerate(dispersions):
        pars={m:(*joint.fixed[m][:2],min(s*s,joint.upper[joint.coordinates.index((m,2))])) for m,s in zip(MODELS,sigmas)}
        try:seeds.append(joint.initial(pars,blocks,jitter=0 if i<8 else (-2 if i%2 else 2),positive=True))
        except RuntimeError as error:seed_failures.append(dict(stage='conditional',sigma=list(sigmas),message=str(error)))
    for row in qmc.Sobol(joint.nspec,scramble=True,seed=2941).random_base2(5):
        if len(seeds)>=count:break
        x=joint.lower[:joint.nspec]+row*(joint.upper[:joint.nspec]-joint.lower[:joint.nspec])
        pars={m:list(joint.fixed[m]) for m in MODELS}
        for j,(m,i) in enumerate(joint.coordinates):pars[m][i]=x[j]
        try:seeds.append(joint.initial(pars,blocks,positive=True))
        except RuntimeError as error:seed_failures.append(dict(stage='conditional_sobol',message=str(error)))
    candidates=[]
    for i,seed in enumerate(seeds[:count]):
        z=np.asarray(seed).copy()
        for refinement in range(10):
            sol=minimize(lambda x:float(np.sum(joint.residual(x)**2)/(2*len(joint.y))),z,
                jac=lambda x:joint.jacobian(x).T@joint.residual(x)/len(joint.y),method='SLSQP',
                bounds=list(zip(joint.lower,joint.upper)),constraints=dict(type='ineq',fun=joint.angular,jac=joint.angular_jac),
                options=dict(ftol=2e-9,maxiter=850))
            z=sol.x;added,minimum=joint.refine(z)
            if not added:break
        if minimum>=-2e-7:
            candidates.append(dict(z=z.copy(),loss=float(np.sum(joint.residual(z)**2)),success=bool(sol.success),message=sol.message,
                angular_minimum_over_PL=minimum,iterations=sol.nit,refinement=refinement,start=i))
        print('FoG',joint.shared,joint.choice,i+1,'success',sol.success,'loss',float(np.sum(joint.residual(z)**2)),'parameters',joint.spectral(z),flush=True)
    good=[v for v in candidates if v['success']];assert good
    result={**min(good,key=lambda v:v['loss']),'multistart':candidates,'conditional_seed_failures':seed_failures}
    return joint.describe(result)


def fit_all(args,core,paper,emulator,prior,metadata,out):
    if (out/'fit_results.json').exists():raise RuntimeError('Completed fits exist; select validate/plot or a new directory')
    rows=paper.read_rows(args.common_directory/'published/figure6_absolute.csv');out.mkdir(parents=True,exist_ok=True)
    data=dict(prior_directory=str(args.separate_bao_directory),prior_fit_sha256=core.digest(args.separate_bao_directory/'fit_results.json'),
        common_directory=str(args.common_directory),preparation_sha256=core.digest(args.common_directory/'preparation.json'),
        source_sha256=core.digest(__file__),loop_builder_sha256=core.digest(bao.__file__),joint_builder_sha256=core.digest(ir.__file__),
        cosmology=metadata['cosmology'],redshift=metadata['zout'],gravity=metadata['gravity'],IR=metadata['IR'],starts=args.starts,
        definition='P_s=exp[-k^2 mu^2 q_FoG] P_clustering,IR + Pshot; q_FoG=sigma_FoG^2 in (Mpc/h)^2; no extra f factor',
        shot='Signed constant shot is added after damping; alpha0shot=1, alpha2shot=0',
        sharing='One independent FoG dispersion per gravity model across both halo bins; separate or shared five EFT/shot values per halo',
        sigma_fog_bounds=[0.,args.sigma_max],fit_range=[.04,.17],samples_per_multipole=65,
        normalization=metadata['normalization'],positivity_grid=[129,129],fits={},nested_checks={},derivative_checks={},nonlinear_global_optimality_proven=False)
    for sharing in SHARING:
        controls=prior['fits'][sharing][POLICY];data['fits'][sharing]={};data['nested_checks'][sharing]={}
        for case in CASES:
            joint=FoG(emulator,core,paper,rows,sharing==SHARING[1],case,controls,args.sigma_max**2)
            nested=abs(float(np.sum(joint.residual(joint.embed_prior(controls))**2))/controls['loss']-1);assert nested<2e-12
            data['nested_checks'][sharing][case]=nested
            fit=fit_positive(joint,controls,args.starts,data['fits'][sharing].get('fixed_bao') if case=='joint_bao' else None)
            assert fit['loss']<=controls['loss']+1e-3
            if case=='joint_bao':assert fit['loss']<=data['fits'][sharing]['fixed_bao']['loss']+1e-3
            data['derivative_checks'][sharing+'/'+case]=bao.derivative_check(joint,fit['z'])
            for m in MODELS:
                sp=fit['spectral'][m];model=emulator.model(m,(sp['alpha_bao'],sp['wiggle_amplitude'],sp['fog_variance']),False)
                for h in HALOS:
                    v=fit['metrics'][h][m];b=v['biases'];nu=v['nuisance'];theta=np.linalg.solve(core.TRANSFORM,np.array([nu[key] for key in core.NAMES]))
                    folder=out/'fits'/sharing/case/h;folder.mkdir(parents=True,exist_ok=True)
                    np.savetxt(folder/f'{m}.txt',core.spectrum(model,b['b1'],b['b2'],theta),header='k P0 P2 P4',fmt='%.15e')
            data['fits'][sharing][case]=fit
            (out/'fit_checkpoint.json').write_text(json.dumps(core.plain(data),indent=2)+'\n')
            print('Finished',sharing,case,'loss',fit['loss'],'spectral',fit['spectral'],flush=True)
    (out/'fit_results.json').write_text(json.dumps(core.plain(data),indent=2)+'\n')
    for src,name in ((__file__,'script_at_fit.py'),(bao.__file__,'loop_builder_at_fit.py'),(ir.__file__,'joint_builder_at_fit.py')):shutil.copy2(src,out/name)


def direct_fog(paper,result,parameters,constants,q,mu):
    """Independent RSD assembly: damp clustering, then add white noise."""
    pars={**parameters,'pshotp':0.,'alpha0shot':1.,'alpha2shot':0.}
    clustering=paper.reconstruct(result,pars,rate='fk',constants=constants,angular_mu=mu)[0][:,1:]
    damping=np.exp(-q*result.kfunctions[:,0,None]**2*np.asarray(mu)[None,:]**2)
    return damping*clustering+parameters.get('pshotp',0.)


def validate(args,core,paper,record,emulator,out):
    data=json.loads((out/'fit_results.json').read_text());s=emulator.spectrum
    assert data['source_sha256']==core.digest(out/'script_at_fit.py')
    assert data['prior_fit_sha256']==core.digest(args.separate_bao_directory/'fit_results.json')
    result=dict(fit_sha256=core.digest(out/'fit_results.json'),script_sha256=core.digest(__file__),checks={},
        max_jacobian_error=max(data['derivative_checks'].values()),nested_checks=data['nested_checks'])
    qmu,qw=np.polynomial.legendre.leggauss(16);hmu,hw=np.polynomial.legendre.leggauss(32);norm_errors=[]
    with tempfile.TemporaryDirectory(prefix='fkpt2-fog-check-') as temp:
        for sharing,cases in data['fits'].items():
            for case,f in cases.items():
                assert f['success'] and f['angular_minimum_over_PL']>=-2e-7
                for m in MODELS:
                    sp=f['spectral'][m];alpha,Aw,q=(sp[k] for k in ('alpha_bao','wiggle_amplitude','fog_variance'))
                    full,nw=s.powers(m,alpha,Aw);raw=bao.probe(args,record,m,(s.k,full),(s.k,nw),Path(temp),nk=21)
                    ef,en,linear,f0,const=emulator.tables(m,alpha,Aw)
                    actual={key:bao.change_zero_lag(raw[key],raw['meta'][1],const['sigma2v'],f0) for key in ('full','nw')}
                    mask=(ef[::15,0]>=.04)&(ef[::15,0]<=.17)
                    le=max(float(np.max(abs(pred[::15,1:28]-actual[key][:,1:28])[mask]/actual[key][mask,27,None])) for key,pred in (('full',ef),('nw',en)));assert le<2e-7
                    growth=float(np.max(abs(raw['linear'][:,2:4]/s.linears[m][:,2:4]-1)));assert growth<4e-14
                    integral=paper.sigma_constants(SimpleNamespace(linear=raw['linear'],f0=f0),bao=105.)
                    assert max(abs(integral[k]/const[k]-1) for k in const)<1e-11
                    gr=s.norm(alpha,Aw)*s.nw*(1+Aw*s.wiggle(alpha))
                    norm_errors.append(abs(float(s.weights@CubicSpline(s.k,gr,bc_type='natural')(s.q))/s.reference_integral-1));assert norm_errors[-1]<2e-13
                    r=SimpleNamespace(kfunctions=actual['full'],kfunctions_nw=actual['nw'],linear=raw['linear'],f0=f0)
                    check=dict(max_loop_error_over_PL=le,max_growth_relative_change=growth,multipoles={},quadrature_16_32={},fine_angular_minimum_over_PL={},knot_angular_minimum_over_PL={})
                    # Independent denser angular grid, keeping k interpolation consistent with the fit.
                    fine=bao.fast_template(core,ef,en,linear,f0,const,fog_variance=q,angular_mu=np.linspace(0.,1.,257))
                    aq=np.linspace(.04,.17,257);norm=np.interp(aq,linear[:,0],linear[:,1])
                    # The fitted angular spectrum is piecewise linear in k.
                    # Check every knot and both boundaries, so an intermediate
                    # native k node cannot hide a negative minimum.
                    knots=np.unique(np.r_[.04,ef[(ef[:,0]>=.04)&(ef[:,0]<=.17),0],.17])
                    knotnorm=np.interp(knots,linear[:,0],linear[:,1])
                    knotmodel=bao.fast_template(core,ef,en,linear,f0,const,fog_variance=q,angular_mu=np.linspace(0.,1.,1025))
                    check['knot_grid_shape']=[len(knots),1025]
                    for h in HALOS:
                        v=f['metrics'][h][m];b=v['biases'];nu=v['nuisance'];pars={**b,**nu}
                        np.testing.assert_allclose(b['bs2'],-4*(b['b1']-1)/7,atol=2e-15);np.testing.assert_allclose(b['b3nl'],32*(b['b1']-1)/315,atol=2e-15)
                        theta=np.linalg.solve(core.TRANSFORM,np.array([nu[key] for key in core.NAMES]))
                        pred=core.spectrum(emulator.model(m,(alpha,Aw,q),False),b['b1'],b['b2'],theta)[::15,1:]
                        projected=[]
                        for mu,w in ((qmu,qw),(hmu,hw)):
                            angle=direct_fog(paper,r,pars,integral,q,mu)
                            projected.append(np.column_stack([np.sum(angle*(w*eval_legendre(ell,mu))[None,:],axis=1)*(2*ell+1)/2 for ell in (0,2,4)]))
                        err=float(np.max(abs(pred-projected[0])[mask]/actual['full'][mask,27,None]));assert err<2e-6,err
                        qe=float(np.max(abs(projected[0]-projected[1])[mask]/actual['full'][mask,27,None]));assert qe<1e-6,qe
                        a=fine['angular_base_fk']@core.monomials(b['b1'],b['b2'])+fine['angular_eft_fk']@theta[:3]
                        a+=theta[3]*(fine['angular_nlo_fk']@np.array([1.,b['b1'],b['b1']**2]))+theta[4]
                        minimum=float(np.min(bao.interpolate_array(fine['k'],a,aq)/norm[:,None]))
                        ka=knotmodel['angular_base_fk']@core.monomials(b['b1'],b['b2'])+knotmodel['angular_eft_fk']@theta[:3]
                        ka+=theta[3]*(knotmodel['angular_nlo_fk']@np.array([1.,b['b1'],b['b1']**2]))+theta[4]
                        knotminimum=float(np.min(bao.interpolate_array(knotmodel['k'],ka,knots)/knotnorm[:,None]))
                        assert min(minimum,knotminimum)>=-2e-7,(sharing,case,m,h,minimum,knotminimum)
                        check['multipoles'][h]=err;check['quadrature_16_32'][h]=qe;check['fine_angular_minimum_over_PL'][h]=minimum;check['knot_angular_minimum_over_PL'][h]=knotminimum
                    result['checks']['/'.join((sharing,case,m))]=check
    result.update(max_loop_error_over_PL=max(c['max_loop_error_over_PL'] for c in result['checks'].values()),
        max_multipole_error_over_PL=max(v for c in result['checks'].values() for v in c['multipoles'].values()),
        max_quadrature_16_32_error_over_PL=max(v for c in result['checks'].values() for v in c['quadrature_16_32'].values()),
        fine_angular_minimum_over_PL=min(v for c in result['checks'].values() for v in c['fine_angular_minimum_over_PL'].values()),
        knot_angular_minimum_over_PL=min(v for c in result['checks'].values() for v in c['knot_angular_minimum_over_PL'].values()),
        angular_positivity_tolerance_over_PL=2e-7,
        max_sigma8_variance_relative_error=max(norm_errors))
    (out/'validation.json').write_text(json.dumps(core.plain(result),indent=2)+'\n');shutil.copy2(__file__,out/'script_at_validation.py')
    print('Direct checks:',result['max_multipole_error_over_PL'],'multipoles/PL; fine angular minimum',result['fine_angular_minimum_over_PL'],flush=True)


def plot_results(args,core,paper,prior,out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    data=json.loads((out/'fit_results.json').read_text());rows=paper.read_rows(args.common_directory/'published/figure6_absolute.csv')
    colors={'F6':'#2166ac','Symmetron':'#d6604d'};labels={'F6':'F6','Symmetron':'Fast Symmetron'}
    q=np.linspace(.04,.17,65);parameters=[];metrics=[];residuals=[]
    for sharing,cases in data['fits'].items():
        for case in ('separate_bao',*CASES):
            f=prior['fits'][sharing][POLICY] if case=='separate_bao' else cases[case]
            for h in HALOS:
                for m in MODELS:
                    v=f['metrics'][h][m];sp={'fog_variance':0.,'sigma_fog':0.,**f['spectral'][m]}
                    parameters.append(dict(sharing=sharing,case=case,halo=h,model=m,**sp,**v['biases'],**v['nuisance']))
                    path=args.separate_bao_directory/'fits'/sharing/POLICY/h/f'{m}.txt' if case=='separate_bao' else out/'fits'/sharing/case/h/f'{m}.txt'
                    t=np.loadtxt(path)
                    for ell in (0,2):
                        x,y=paper.reference_curve(rows,h,core.REF[m],ell);ref=np.interp(q,x,y);pred=q*np.interp(q,t[:,0],t[:,ell//2+1]);pct=100*(pred/ref-1)
                        np.testing.assert_allclose(np.sqrt(np.mean(pct*pct)),v['P'+str(ell)]['rms_percent'],rtol=2e-12)
                        metrics.append(dict(sharing=sharing,case=case,halo=h,model=m,ell=ell,**v['P'+str(ell)],loss_all=f['loss']))
                        residuals.extend(dict(sharing=sharing,case=case,halo=h,model=m,ell=ell,k=k,paper_kP=y,predicted_kP=p,residual_percent=r) for k,y,p,r in zip(q,ref,pred,pct))
    for filename,table in (('parameters.csv',parameters),('metrics.csv',metrics),('residuals.csv',residuals)):
        with (out/filename).open('w',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=list(table[0]));writer.writeheader();writer.writerows(table)
    for sharing,suffix in zip(SHARING,('separate','shared')):
        fig,axes=plt.subplots(2,2,figsize=(11.8,7.3),sharex=True)
        fig.subplots_adjust(top=.75,bottom=.125,left=.08,right=.98,hspace=.16,wspace=.16)
        best=data['fits'][sharing]['joint_bao']
        for j,h in enumerate(HALOS):
            for i,ell in enumerate((0,2)):
                ax=axes[i,j];ax.axhline(0,color='.25',lw=.8)
                for m in MODELS:
                    for case,style in (('separate_bao','--'),('fixed_bao',':'),('joint_bao','-')):
                        r=[r for r in residuals if r['sharing']==sharing and r['case']==case and r['halo']==h and r['model']==m and r['ell']==ell]
                        ax.plot(q,[r['residual_percent'] for r in r],style,color=colors[m],lw=1.8)
                ax.grid(alpha=.2);ax.set_xlim(.04,.17);ax.set_ylabel(r'$100(P_%d/P_{%d,\rm paper}-1)$ [%%]'%(ell,ell))
                if i==0:ax.set_title('Halo bin '+h[-1],fontsize=11)
                else:ax.set_xlabel(r'$k\ [h\,{\rm Mpc}^{-1}]$')
        handles=[Line2D([],[],color=colors[m],label=labels[m],lw=2) for m in MODELS]
        handles.extend([Line2D([],[],color='.3',ls=s,label=l) for s,l in (('--','Separate BAO, no FoG'),(':','Free FoG, BAO held fixed'),('-','Free FoG and BAO refitted'))])
        fig.legend(handles=handles,loc='upper center',bbox_to_anchor=(.5,.94),ncol=3,frameon=False,fontsize=9.2)
        title='Separate EFT and shot noise' if sharing==SHARING[0] else 'EFT and shot noise shared per halo bin'
        fig.suptitle(r'$\Omega_m=0.281$, $z=0.5$: '+title,fontsize=13,y=.991)
        for i,m in enumerate(MODELS):
            sp=best['spectral'][m]
            fig.text(.5,.83-i*.032,rf'{labels[m]} joint fit: $\sigma_{{\rm FoG}}={sp["sigma_fog"]:.4f}\,h^{{-1}}\,\mathrm{{Mpc}}$, $\alpha_{{\rm BAO}}={sp["alpha_bao"]:.5f}$, $A_w={sp["wiggle_amplitude"]:.4f}$',ha='center',fontsize=10,color=colors[m])
        fig.text(.08,.036,'Fixed gravity, co-evolution and standard IR; signed white noise added after Gaussian FoG; total angular power constrained nonnegative.',fontsize=8.4)
        fig.text(.08,.012,'Reference: arXiv:2506.09304v3, Fig. 6 (CC BY 4.0), digitized curves with correlated raster-reading errors.',fontsize=8.4)
        for ext in ('png','svg'):fig.savefig(out/f'residuals_vs_separate_bao_{suffix}.{ext}',dpi=180)
        plt.close(fig)
    write_report(args,prior,data,out);shutil.copy2(__file__,out/'script_at_plot.py')


def write_report(args,prior,data,out):
    base=prior['fits'][SHARING[0]][POLICY];Om=data['cosmology']['Om'];z=data['redshift'];a=1/(1+z)
    velocity_factor=a*100*np.sqrt(Om*(1+z)**3+1-Om)
    lines=['Free Gaussian FoG at Omega_m=0.281, z=0.5','='*58,'',data['definition'],data['shot'],
        'One sigma_FoG per gravity model shared across both halo bins; sigma_FoG is a comoving displacement dispersion in h^-1 Mpc.',
        f'With the convention sigma_FoG=sigma_v/(a H/h), velocity dispersion is {velocity_factor:.8f} * sigma_FoG km/s at this redshift.',
        'Fit q_FoG=sigma_FoG^2>=0 rather than sigma itself to retain a nonzero derivative at the no-FoG limit.',
        'Gaussian FoG multiplies the complete IR clustering prediction including EFT/NLO terms, then signed constant shot is added.',
        'Standard IR amplitude stays at 1; the IR scale, displacement integrals and velocity variance in native D/NLO terms are unchanged.',
        'Fixed gravity: F6 |fR0|=1e-6; fast Symmetron beta0=1, m0=1 h/Mpc, a_ssb=.5; unchanged f(k), D(k) and MG/GR boost.',
        'Fixed Omega_m=.281, Omega_b=.046, h=.697, n_s=.971, sigma8(0)=.848, z=.5 and reference GR sigma8 normalization.',
        'b1,b2 refit per model/halo; bs2=-4(b1-1)/7, b3nl=32(b1-1)/315. Three EFT terms, ctilde and signed white shot are free.',
        f'Search sigma_FoG bounds={data["sigma_fog_bounds"]} h^-1 Mpc; .85<=alpha<=1.15, 0<=A_w<=3, b1>=1e-6; other nuisance parameters unbounded.',
        'Nonnegative TOTAL angular power is enforced over .04<=k<=.17 h/Mpc on a 129x129 grid, with active constraint refinement.',
        'Validation checks a 257x257 grid and every native k knot/boundary with 1025 mu samples; positivity tolerance is 2e-7 PL.',
        'A nonnegative Gaussian alone does not enforce positivity when signed noise/EFT are present.','',
        f'Separate-BAO reference residual sum={base["loss"]:.8f}.']
    for sharing,cases in data['fits'].items():
        old=prior['fits'][sharing][POLICY]
        lines+=['',sharing,'-'*len(sharing)]
        for case,f in cases.items():
            lines.append(f'{case}: sum={f["loss"]:.8f}, {100*(1-f["loss"]/old["loss"]):.5f}% lower than matched separate-BAO baseline; boundaries={f["boundary_parameters"]}; min P/PL={f["angular_minimum_over_PL"]:.6g}.')
            for m in MODELS:
                sp=f['spectral'][m]
                lines.append(f'  {m}: {sp}; equivalent sigma_v={velocity_factor*sp["sigma_fog"]:.7f} km/s.')
                for h in HALOS:
                    v=f['metrics'][h][m];b=old['metrics'][h][m]
                    lines.append(f'    {h}: P0 {b["P0"]["rms_percent"]:.7f} -> {v["P0"]["rms_percent"]:.7f}%; P2 {b["P2"]["rms_percent"]:.7f} -> {v["P2"]["rms_percent"]:.7f}%; max|P0/P2|={v["P0"]["max_absolute_percent"]:.5f}/{v["P2"]["max_absolute_percent"]:.5f}%.')
    separate=data['fits'][SHARING[0]]['joint_bao']['loss'];shared=data['fits'][SHARING[1]]['joint_bao']['loss']
    lines+=['',f'With BAO/FoG refitted, sharing the five EFT/shot values between models raises the residual sum by {100*(shared/separate-1):.5f}%.',
        '', 'Checks and interpretation','-------------------------',
        'Gaussian FoG is a phenomenological completion of the existing EFT spectrum; its leading k^2 mu^2 response overlaps EFT freedom.',
        'These fits do not establish a measured physical velocity distribution or a modified-gravity prediction for FoG.',
        'Same Figure 6 targets, .04<=k<=.17 h/Mpc, 65 uniform samples per multipole and pixel-scale weights as the separate-BAO fit.',
        'Correlated raster reading errors make residual sums descriptive, not statistical chi-square values or confidence intervals.',
        'Multistart nonlinear optimization is not a proof of global optimality. Zero/boundary dispersions are explicitly flagged.',
        f'Max nested no-FoG relative loss error={max(e for c in data["nested_checks"].values() for e in c.values()):.3e}.',
        f'Max fit-Jacobian check error relative to max(1,|J|)={max(data["derivative_checks"].values()):.3e}.']
    for case in CASES:
        starts=data['fits'][SHARING[0]][case]['multistart'];losses=[x['loss'] for x in starts if x['success']]
        lines.append(f'{case}: {len(losses)}/{len(starts)} starts converged; final sums span {min(losses):.7f} to {max(losses):.7f}. Distinct local minima make the wide dispersion starts material.')
    if (out/'validation.json').exists():
        v=json.loads((out/'validation.json').read_text());lines.extend([f'Fresh native loops/RSD error/PL={v["max_multipole_error_over_PL"]:.3e}; GL16/GL32 error/PL={v["max_quadrature_16_32_error_over_PL"]:.3e}.',
            f'Finer 257x257 angular-grid minimum P/PL={v["fine_angular_minimum_over_PL"]:.7g}; native-k-knot/1025-mu minimum={v["knot_angular_minimum_over_PL"]:.7g}.',
            f'Max GR sigma8 variance relative error={v["max_sigma8_variance_relative_error"]:.3e}.'])
    lines+=['','Files: fit_results.json, validation.json, parameters.csv, metrics.csv, residuals.csv, fits/ (k P0 P2 P4), source snapshots.',
        'Figures: residuals_vs_separate_bao_separate.png/.svg, residuals_vs_separate_bao_shared.png/.svg.',
        'Reference: Gerardo et al., arXiv:2506.09304v3 Figure 6 (CC BY 4.0); digitization provenance retained in the common-BAO directory.','']
    (out/'report.txt').write_text('\n'.join(lines))


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--separate-bao-directory',type=Path,default=PROJECT/'Output_Symmetron_BAO_separate_models_Om0281_z05')
    ap.add_argument('--output',type=Path,default=PROJECT/'Output_Symmetron_FoG_fits_Om0281_z05')
    ap.add_argument('--probe',type=Path,default=Path('/tmp/fkpt2-bao-loop-probe'))
    ap.add_argument('--backend-path',type=Path)
    ap.add_argument('--threads',type=int,default=4)
    ap.add_argument('--starts',type=int,default=16)
    ap.add_argument('--sigma-max',type=float,default=20.)
    ap.add_argument('--stage',choices=('fit','validate','plot','all'),default='all')
    args=ap.parse_args();args.separate_bao_directory=args.separate_bao_directory.resolve();out=args.output.resolve()
    if args.separate_bao_directory==out or args.separate_bao_directory in out.parents or out in args.separate_bao_directory.parents:ap.error('Use distinct non-nested directories')
    if args.starts<6 or args.threads<1 or not np.isfinite(args.sigma_max) or args.sigma_max<=0:ap.error('Require six starts, positive threads and finite positive sigma-max')
    sys.path.insert(0,str(args.backend_path.resolve() if args.backend_path else PROJECT/'python'))
    fkpt2=importlib.import_module('fkpt2');core=importlib.import_module('refit_symmetron_biases')
    paper=importlib.import_module('reproduce_symmetron_paper');fixed=importlib.import_module('fit_symmetron_full_paper')
    prior=json.loads((args.separate_bao_directory/'fit_results.json').read_text());args.common_directory=Path(prior['common_directory'])
    metadata=json.loads((args.common_directory/'preparation.json').read_text());source=Path(metadata['source']);record=json.loads((source/'comparison.json').read_text())
    metadata['zout']=record['common_parameters']['zout'];assert metadata['zout']==.5
    assert metadata['cosmology']['Om']==.281 and record['cosmology']['Om']==.281
    assert core.digest(args.common_directory/'fit_results.json')==prior['common_fit_sha256']
    assert core.digest(args.common_directory/'preparation.json')==prior['common_preparation_sha256']
    assert core.digest(source/'comparison.json')==metadata['source_metadata_sha256']
    assert core.digest(record['input'])==metadata['input_sha256']==record['input_sha256']
    for m in MODELS:assert core.digest(args.common_directory/'grid'/f'{m}.npz')==metadata['models'][m]['grid_sha256']
    spectrum=bao.Spectrum(source,record,paper);emulator=FoGEmulator(args.common_directory,spectrum,core,paper,fixed)
    if args.stage in ('fit','all'):fit_all(args,core,paper,emulator,prior,metadata,out)
    if args.stage in ('validate','all'):validate(args,core,paper,record,emulator,out)
    if args.stage in ('plot','all'):plot_results(args,core,paper,prior,out)
    print('Saved free FoG fits to',out,flush=True)


if __name__=='__main__':main()

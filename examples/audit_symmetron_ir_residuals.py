#!/usr/bin/env python3
"""Audit CLASS, BAO splitting and IR conventions without fitting gravity.

IR controls use exactly the previous CLASS spectrum and saved gravity loops,
so they isolate assembly changes. The separate audited refit uses freshly
computed dense CLASS/native loops. Nonstandard controls are never promoted
to physical fixes because they reduce a curve-fitting residual.
"""
import argparse
import importlib
import json
from pathlib import Path
import shutil
import sys

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.special import hyp2f1

PROJECT=Path(__file__).resolve().parents[1]
CONFIGS={
    "standard104":{},
    "quoted_bao105":{"bao":105.},
    "native_f0":{"rate":"f0"},
    "cutoff_0p2":{"ir_cutoff":.2},
    "cutoff_0p8":{"ir_cutoff":.8},
    "printed_eq444":{"ir_compensation":"printed_eq444"},
    "no_compensation":{"ir_compensation":"none"},
    "no_IR":{"ir_scale":0.},
}


def control_template(core,paper,fixedfit,source,record,name,model,config):
    """Change only IR assembly, retaining native multipole calibration."""
    varied={k:a.copy() for k,a in model.items()}
    result=core.load_result(source,record,name)
    const=record['results']['halos1'][name]['constants']
    zero=dict(alpha0=0.,alpha2=0.,alpha4=0.,ctilde=0.,pshotp=0.)
    config=dict(config);rate=config.pop('rate','fk')
    # Obtain effective displacement integrals once; sigma_v is unchanged.
    effective=paper.reconstruct(result,{**zero,**core.biases(1.,0.)},rate=rate,constants=const,**config)[1]
    for mu,weight,base,eft,nlo in ((model['mu'],None,'angular_base_fk','angular_eft_fk','angular_nlo_fk'),
            (*np.polynomial.legendre.leggauss(16),'base_fk','eft_fk','nlo_fk')):
        differences=[]
        for b,d in core.POINTS:
            pars={**zero,**core.biases(b,d)}
            before=paper.reconstruct(result,pars,rate='fk',constants=const,angular_mu=mu)[0][:,1:]
            after=paper.reconstruct(result,pars,rate=rate,constants=effective,angular_mu=mu,
                ir_compensation=config.get('ir_compensation','kaiser'))[0][:,1:]
            differences.append(after-before)
        delta=core.coefficients(differences)
        dn=[]
        for b in (1.,2.,3.):
            old=fixedfit.angular_response(paper,result,core.biases(b,0),const,mu,'fk')
            new=fixedfit.angular_response(paper,result,core.biases(b,0),effective,mu,rate)
            dn.append(new[:,:,3]-old[:,:,3])
        dc=core.c_coefficients(dn);de=new[:,:,:3]-old[:,:,:3]
        if weight is not None:
            delta=core.project(delta,mu,weight);dc=core.project(dc,mu,weight);de=core.project(de,mu,weight)
        varied[base]+=delta;varied[eft]+=de;varied[nlo]+=dc
    if config.get('ir_scale')==0:
        # Without IR mixing, a pure Legendre c4 has exactly zero P0/P2
        # projection. Do not let native/Python subtraction roundoff turn
        # this null direction into an enormous spurious fitted response.
        varied['eft_fk'][:,:2,2]=0.
    return varied


def plot(paper,core,baseline,audited,oldmodels,newmodels,rows,out):
    plt=paper.plt
    fig,axes=plt.subplots(2,2,figsize=(12,7.8),sharex=True)
    fig.subplots_adjust(left=.09,right=.98,bottom=.13,top=.80,hspace=.27,wspace=.25)
    fig.suptitle('Oscillatory residuals after the CLASS and IR audit',x=.09,y=.97,ha='left',fontsize=16,weight='bold')
    fig.text(.09,.925,'Ωm = 0.281, z = 0.5 | free biases with co-evolution | fixed gravity | separate nuisance fits',fontsize=10)
    fig.text(.09,.885,'Solid: dense CLASS, BAO = 105 Mpc/h. Dashed: previous CLASS, BAO = 104 Mpc/h. Standard one-loop IR.',fontsize=9)
    for j,h in enumerate(('halos1','halos2')):
        for i,ell in enumerate((0,2)):
            ax=axes[i,j]
            for name in core.MODELS:
                q=np.linspace(.04,.17,401);x,y=paper.reference_curve(rows,h,core.REF[name],ell);ref=np.interp(q,x,y)
                for data,models,ls in ((audited,newmodels,'-'),(baseline,oldmodels,'--')):
                    f=data['fits']['nonnegative_power_signed'][h]['separate_'+name];b=f['metrics'][name]['biases']
                    t=core.spectrum(models[name],b['b1'],b['b2'],np.asarray(f['theta']))
                    ax.plot(q,100*(q*np.interp(q,t[:,0],t[:,i+1])/ref-1),color=core.COLORS[name],ls=ls,lw=1.7,
                        label=core.LABELS[name] if ls=='-' else None,alpha=1 if ls=='-' else .65)
            ax.axhline(0,color='gray',lw=.8);ax.set_xlim(.04,.17);ax.grid(alpha=.2)
            ax.set_title(f'{h.capitalize()} · $P_{ell}$');ax.set_ylabel('(fit / paper − 1) [%]')
            if i==1:ax.set_xlabel(r'$k\ [h\,\mathrm{Mpc}^{-1}]$')
    fig.legend(*axes[0,0].get_legend_handles_labels(),loc='upper center',bbox_to_anchor=(.53,.855),ncol=3,frameon=False)
    fig.text(.09,.035,'Nonnegative total angular power; signed constant offsets. Both Symmetron versions target the published fast curve.',fontsize=8.5)
    fig.text(.09,.014,'Reference: arXiv:2506.09304v3, Fig. 6 (CC BY 4.0). Raster curves have no observational covariance.',fontsize=8.5)
    paper.save(fig,out,'residuals_before_after_audit')


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--baseline-fits',type=Path,default=PROJECT/'Output_Symmetron_signed_shot_freebias_Om0281_z05')
    ap.add_argument('--audited-fits',type=Path,default=PROJECT/'Output_Symmetron_IR_audited_fits_Om0281_z05')
    ap.add_argument('--output',type=Path,default=PROJECT/'Output_Symmetron_IR_audit_Om0281_z05')
    ap.add_argument('--folps-reference',type=Path)
    ap.add_argument('--backend-path',type=Path)
    ap.add_argument('--starts',type=int,default=12)
    ap.add_argument('--controls-only',action='store_true',help='Save independent controls while the primary native refits are still running')
    ap.add_argument('--resume',action='store_true',help='Reuse controls with matching source, input and backend hashes')
    args=ap.parse_args()
    sys.path.insert(0,str(args.backend_path.resolve() if args.backend_path else PROJECT/'python'))
    fkpt2=importlib.import_module('fkpt2');paper=importlib.import_module('reproduce_symmetron_paper')
    core=importlib.import_module('refit_symmetron_biases');fixedfit=importlib.import_module('fit_symmetron_full_paper')
    independent=importlib.import_module('audit_symmetron_conventions')
    root,out=args.baseline_fits.resolve(),args.output.resolve();out.mkdir(parents=True,exist_ok=True)
    if out==root or root in out.parents or out in root.parents:ap.error('Use distinct non-nested directories')
    d=json.loads((root/'fit_results.json').read_text());source=Path(d['source_directory']);r=json.loads((source/'comparison.json').read_text())
    assert d['cosmology']['Om']==.281 and core.digest(d['input'])==d['input_sha256']
    source_hash=core.digest(source/'comparison.json');baseline_hash=core.digest(root/'fit_results.json')
    rows=paper.read_rows(root/'published/figure6_absolute.csv')
    models={m:dict(np.load(root/'templates'/f'{m}.npz')) for m in core.MODELS}
    audit=dict(cosmology=d['cosmology'],baseline_fits=str(root),baseline_sha256=baseline_hash,
        pdf=r['digitization']['pdf'],pdf_sha256=r['digitization']['pdf_sha256'],controls={},growth={},
        source_sha256=core.digest(__file__),backend_sha256=core.digest(fkpt2.__file__),
        limits='Raster curves, not independent data; nonlinear multistart accuracy diagnostics, no statistical rejection or global optimality proof.')
    cached={}
    if args.resume and (out/'audit_checkpoint.json').exists():
        cached=json.loads((out/'audit_checkpoint.json').read_text())
        assert all(cached[key]==audit[key] for key in ('source_sha256','backend_sha256','baseline_sha256'))
    k,pk=np.loadtxt(d['input'],unpack=True);k0,p0=np.loadtxt(source/'class/paper_refit_z1_pk.dat',unpack=True)
    sigma0,sigmaz=independent.sigma8(k0,p0),independent.sigma8(k,pk)
    om=d['cosmology']['Om'];growth=lambda a:a*hyp2f1(1/3,1,11/6,-(1-om)/om*a**3)
    expected=d['cosmology']['sigma8_today']*growth(1/1.5)/growth(1.)
    np.testing.assert_allclose(sigma0,.848,rtol=2e-6);np.testing.assert_allclose(sigmaz,expected,rtol=2e-4)
    audit['CLASS']=dict(sigma8_z0=sigma0,sigma8_z05=sigmaz,analytic_LCDM_sigma8_z05=expected,
        spectrum_headers=Path(d['input']).read_text().splitlines()[:4],density_conversion=r['class_regeneration'],
        z05_to_z0_power_ratio_max_variation=float(np.ptp(pk/p0)))
    lcdm=np.loadtxt(source/'halos1/LCDM/linear.txt')
    public=independent.public_module(args.folps_reference.resolve()/'FOLPSnu.py') if args.folps_reference else None
    if public:audit['public_reference']=dict(file=str(args.folps_reference.resolve()/'FOLPSnu.py'),sha256=core.digest(args.folps_reference/'FOLPSnu.py'))
    for name in core.MODELS:
        result=core.load_result(source,r,name);lin=result.linear
        dd,ff=independent.independent_growth('Symmetron' if name=='SymmetronFull' else name,np.r_[0.,lin[:,0]])
        error=float(np.max(abs(lin[:,2]/ff[1:]-1)));boost=float(np.max(abs((lin[:,1]/lcdm[:,1])/(dd[1:]/dd[0])**2-1)))
        assert error<3e-7 and boost<3e-7
        audit['growth'][name]=dict(max_f_relative_error=error,max_Eq51_boost_relative_error=boost,
            native_integrals=r['results']['halos1'][name]['constants'],independent_integrals=paper.sigma_constants(result))
        if public:
            _,nw=public.pknwJ(lin[:,0],lin[:,1],d['cosmology']['h']);mask=(lin[:,0]>=.04)&(lin[:,0]<=.17)
            audit['growth'][name]['native_vs_public_nowiggle_max_fraction']=float(np.max(abs(nw[mask]/lin[mask,4]-1)))
    metrics=[]
    for label,config in CONFIGS.items():
        if label in cached.get('controls',{}):
            audit['controls'][label]=cached['controls'][label]
            for h,groups in audit['controls'][label]['fits'].items():
                for group,fit in groups.items():
                    for m,v in fit['metrics'].items():
                        metrics.append(dict(control=label,halo=h,fit=group,model=m,P0_rms_percent=v['P0']['rms_percent'],P2_rms_percent=v['P2']['rms_percent'],
                            loss=fit['loss'],pshotp=fit['nuisance']['pshotp'],angular_minimum_over_PL=fit['angular_minimum_over_PL']))
            print('Reused verified IR control:',label,flush=True)
            continue
        varied={m:control_template(core,paper,fixedfit,source,r,m,models[m],config) for m in core.MODELS}
        audit['controls'][label]=dict(settings=config,fits={})
        for h in ('halos1','halos2'):
            cases={m:core.data_case(paper,m,varied[m],rows,h,.04,.17,65) for m in core.MODELS}
            audit['controls'][label]['fits'][h]={}
            for group,names in {**{'separate_'+m:(m,) for m in core.MODELS},'all_three':core.MODELS}.items():
                prob=core.Problem([cases[m] for m in names],nonnegative_shot=False)
                prior={m:[d['fits']['nonnegative_power_signed'][h][group]['metrics'][m]['biases'][v] for v in ('b1','b2')] for m in names}
                best,found=core.fit_unrestricted(prob,prior,args.starts,1701)
                fit,candidates=core.fit_positive(prob,prior,best,count=6)
                successful=[v for v in candidates if v['success']]
                if label=='standard104':
                    old=d['fits']['nonnegative_power_signed'][h][group]
                    z=np.asarray(old['z']);angular=prob.evaluate(z,angular=True,dense=True)[0]
                    assert np.min(angular)>-2e-7
                    successful.append(dict(z=z,loss=float(np.sum(prob.residual(z)**2)),success=True,
                        message='Verified identical-control reference optimum'))
                if not successful:raise RuntimeError((label,h,group,[(v['loss'],v['message']) for v in candidates]))
                chosen=min(successful,key=lambda v:v['loss'])
                fit=core.metrics(prob,chosen)
                fit['search_diagnostics']=dict(successful_candidates=len(successful),total_candidates=len(candidates),
                    lowest_feasible_objective=fit['loss'] if not candidates else min(v['loss'] for v in candidates),
                    all_candidate_messages=[dict(loss=v['loss'],success=v['success'],message=v['message']) for v in candidates])
                audit['controls'][label]['fits'][h][group]=fit
                if label=='standard104':
                    old=d['fits']['nonnegative_power_signed'][h][group]['loss']
                    assert abs(fit['loss']/old-1)<2e-6,(h,group,fit['loss'],old)
                for m,v in fit['metrics'].items():
                    metrics.append(dict(control=label,halo=h,fit=group,model=m,P0_rms_percent=v['P0']['rms_percent'],P2_rms_percent=v['P2']['rms_percent'],
                        loss=fit['loss'],pshotp=fit['nuisance']['pshotp'],angular_minimum_over_PL=fit['angular_minimum_over_PL']))
        print('IR control complete:',label,flush=True)
        (out/'audit_checkpoint.json').write_text(json.dumps(core.plain(audit),indent=2)+'\n')
    core.save_csv(out/'IR_control_fits.csv',metrics)
    if args.controls_only:
        print('Saved completed controls; rerun with --resume after primary refits finish.',flush=True)
        return
    audited=json.loads((args.audited_fits/'fit_results.json').read_text())
    audit['audited_fits']=dict(path=str(args.audited_fits.resolve()),sha256=core.digest(args.audited_fits/'fit_results.json'),ir_settings=audited['ir_settings'])
    audit['audited_numerical_checks']=json.loads((Path(audited['source_directory'])/'comparison.json').read_text())['numerical_checks']
    newmodels={m:dict(np.load(args.audited_fits/'templates'/f'{m}.npz')) for m in core.MODELS}
    q=np.linspace(.04,.17,1001);kd,pd=np.loadtxt(audited['input'],unpack=True)
    po=np.exp(CubicSpline(np.log(k),np.log(pk))(np.log(q)));pn=np.exp(CubicSpline(np.log(kd),np.log(pd))(np.log(q)))
    audit['CLASS']['dense_vs_original_max_fraction']=float(np.max(abs(pn/po-1)))
    core.save_csv(out/'class_spectrum_check.csv',[dict(k=x,original_PL=a,dense_PL=b,relative_change=b/a-1) for x,a,b in zip(q,po,pn)])
    core.save_csv(out/'IR_control_fits.csv',metrics)
    (out/'audit_results.json').write_text(json.dumps(core.plain(audit),indent=2)+'\n')
    shutil.copy2(__file__,out/'audit_script_at_compute.py')
    plot(paper,core,d,audited,models,newmodels,rows,out)
    lines=['CLASS and IR audit at Omega_m=.281','='*45,'',
        'No verified error was found in the native CLASS-unit/normalization or standard one-loop IR conventions.',
        'CLASS: Omega_b and Omega_cdm are converted to physical densities with h^2; P(k) is in (Mpc/h)^3 at z=.5.',
        f'Independent sigma8(z=0)={sigma0:.12g}; sigma8(z=.5)={sigmaz:.12g}; LCDM analytic value={expected:.12g}.',
        'Native f(k) and the same-redshift MG/GR spectrum boost obey an independent DOP853 calculation.',
        'The public FOLPS code includes the Kaiser factor in the BAO compensation, as native fkPT2 does.',
        'The printed Eq4.44 omits it; literal and absent-compensation controls do not preserve the one-loop SPT expansion.',
        'These controls are NOT bug fixes, even when their digitized-curve objective is lower.',
        'New analytic tests check cubic-order recovery of SPT, exact compensation differences, smooth-spectrum and signed-shot limits.',
        'BAO=104 (public FOLPS) versus the quoted approximate 105 is a small prescription choice, not an established solver error.',
        'The main rerun uses BAO=105 and newly generated dense CLASS inputs; native physical defaults remain unchanged.',
        'IR controls below all use the OLD identical spectrum and loops, with b1,b2 and five nuisance coefficients refitted.',
        'Gravity, co-evolution, fit range .04-.17, shot convention and nonnegative total angular power are held fixed.',
        'The no_IR, no_compensation and printed_eq444 rows are sensitivity controls, not endorsed physical models.',
        'Both Symmetron predictions use the same published fast-Symmetron Fig6 target. No published Full curve is available.',
        'The public/native no-wiggle split differs numerically; the split is scheme-dependent. Its mismatch alone is not a native bug.',
        'Exact author CLASS/split tables and modified FOLPS source are unavailable in the supplied files.',
        'Residual oscillations therefore cannot be assigned uniquely to an author input or implementation choice.',
        'No arbitrary damping, cosmological shift or extra oscillatory correction has been adopted to force agreement.',
        'Raster samples are correlated; fit penalties are descriptive and not statistical significance levels.','',
        'Separate positive-angular-power fits: P0/P2 RMS [%]','-'*55]
    for row in metrics:
        if row['fit'].startswith('separate_'):lines.append(f"{row['control']:20} {row['halo']} {row['model']:16} {row['P0_rms_percent']:8.4f} {row['P2_rms_percent']:8.4f}")
    lines+=['','Audited primary refits: separate -> all-three sharing, P0/P2 RMS [%]','-'*70]
    for h,gs in audited['fits']['nonnegative_power_signed'].items():
        for m in core.MODELS:
            a,b=gs['separate_'+m]['metrics'][m],gs['all_three']['metrics'][m]
            lines.append(f"{h} {m:16} P0 {a['P0']['rms_percent']:.4f} -> {b['P0']['rms_percent']:.4f}; P2 {a['P2']['rms_percent']:.4f} -> {b['P2']['rms_percent']:.4f}")
    (out/'audit_report.txt').write_text('\n'.join(lines)+'\n')
    assert core.digest(source/'comparison.json')==source_hash and core.digest(root/'fit_results.json')==baseline_hash
    print('Saved audit to',out,flush=True)


if __name__=='__main__':main()

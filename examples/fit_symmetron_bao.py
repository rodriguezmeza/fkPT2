#!/usr/bin/env python3
"""Common input-BAO dilation/amplitude with fixed-gravity signed-bias refits.

P_GR,test(k)=N P_GR,nw(k)[1+A_w O_GR(k/alpha)], O=P_GR/P_GR,nw-1.
N preserves the reference GR sigma8 today. The same GR seed is propagated
with each fixed MG growth boost; f(k) itself is never dilated or fitted.
Native loop integrals are quadratic in input power, allowing exact amplitude
response polynomials at fixed alpha and a validated cubic alpha interpolation.
"""
import argparse
from collections import OrderedDict
import csv
import importlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
from types import SimpleNamespace

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.optimize import least_squares, minimize
from scipy.special import eval_legendre
from scipy.stats import qmc

PROJECT=Path(__file__).resolve().parents[1]
MODELS=('F6','Symmetron')
HALOS=('halos1','halos2')
SPECTRAL_CASES=('baseline','dilation','amplitude','both')
IR=dict(bao=105.,ir_cutoff=.4,rate='fk',ir_compensation='kaiser')


class Spectrum:
    def __init__(self,source,record,paper):
        self.k,self.pk,_,_,self.nw=np.loadtxt(source/'halos1/LCDM/linear.txt').T
        self.osc=self.pk/self.nw-1
        self.osp=CubicSpline(self.k,self.osc,bc_type='natural')
        self.linears={m:np.loadtxt(source/'halos1'/m/'linear.txt') for m in MODELS}
        self.smooth={m:self.nw*self.linears[m][:,1]/self.pk for m in MODELS}
        self.f0={m:record['results']['halos1'][m]['f0'] for m in MODELS}
        # Integrate the same spline that the native loop engine samples.
        q,w=paper.quadrature_intervals(self.k)
        x=8*q;W=3*(np.sin(x)-x*np.cos(x))/x**3
        z0=np.loadtxt(source/'class/paper_refit_z1_pk.dat')
        z5=np.loadtxt(record['input'])
        np.testing.assert_array_equal(z0[:,0],z5[:,0])
        ratio=CubicSpline(np.log(z0[:,0]),np.log(z0[:,1]/z5[:,1]),bc_type='natural')
        growth_ratio=np.exp(ratio(np.clip(np.log(q),np.log(z0[0,0]),np.log(z0[-1,0]))))
        self.q=q;self.weights=w*q*q*W*W*growth_ratio/(2*np.pi**2)
        self.reference_integral=float(self.weights@CubicSpline(self.k,self.pk,bc_type='natural')(q))
        self.smooth_integral=float(self.weights@CubicSpline(self.k,self.nw,bc_type='natural')(q))
        self.normcache={}
        self.velocity_weights={m:w*(CubicSpline(self.k,self.linears[m][:,2],bc_type='natural')(q)/self.f0[m])**2/(6*np.pi**2) for m in MODELS}
        self.velocity_smooth={m:float(self.velocity_weights[m]@CubicSpline(self.k,self.smooth[m],bc_type='natural')(q)) for m in MODELS}
        self.velocity_cache={}

    def wiggle(self,alpha):
        q=self.k/alpha
        return np.where((q>=self.k[0])&(q<=self.k[-1]),self.osp(q),0.)

    def norm(self,alpha,amplitude):
        key=float(alpha)
        if key not in self.normcache:
            if len(self.normcache)>3000:self.normcache.clear()
            wave=self.nw*self.wiggle(alpha)
            self.normcache[key]=float(self.weights@CubicSpline(self.k,wave,bc_type='natural')(self.q))
        return self.reference_integral/(self.smooth_integral+amplitude*self.normcache[key])

    def powers(self,model,alpha,amplitude,normalized=True):
        scale=self.norm(alpha,amplitude) if normalized else 1.
        full=scale*self.smooth[model]*(1+amplitude*self.wiggle(alpha))
        smooth=scale*self.smooth[model]
        assert np.min(full)>0 and np.min(smooth)>0
        return full,smooth

    def velocity_variance(self,model,alpha,amplitude):
        key=(model,float(alpha))
        if key not in self.velocity_cache:
            if len(self.velocity_cache)>3000:self.velocity_cache.clear()
            self.velocity_cache[key]=float(self.velocity_weights[model]@CubicSpline(self.k,self.smooth[model]*self.wiggle(alpha),bc_type='natural')(self.q))
        return self.norm(alpha,amplitude)*(self.velocity_smooth[model]+amplitude*self.velocity_cache[key])


def probe(args,record,model,full,smooth,root,nk=301):
    fp=root/'full.txt';np.savetxt(fp,np.c_[full[0],full[1]],fmt='%.17e')
    npth=root/'smooth.txt';np.savetxt(npth,np.c_[smooth[0],smooth[1]],fmt='%.17e')
    prefix=root/'native'
    pars={**record['common_parameters'],**record['gravity'][model],
        'fnamePS':record['input'],'Nk':nk,'nquadSteps':800,'verbose':0,'numberThreads':args.threads}
    command=[str(args.probe.resolve()),f'probe_prefix={prefix}',f'probe_full={fp}',f'probe_nw={npth}',
        'probe_eds=0','probe_separate=0',*[f'{k}={v}' for k,v in pars.items()]]
    subprocess.run(command,capture_output=True,text=True,check=True)
    return {name:np.loadtxt(str(prefix)+'_'+suffix+'.txt') for name,suffix in
        (('linear','linear'),('full','loops'),('nw','loops_nw'),('meta','constants'))}


def amplitude_coefficients(anchors):
    a,b,c=np.asarray(anchors)
    second=(c-2*b+a)/2
    return np.stack((a,b-a-second,second),axis=-1)


def change_zero_lag(table,old_sigma,new_sigma,f0):
    table=table.copy();k=table[:,0];r=table[:,28]/f0;delta=old_sigma-new_sigma
    table[:,12]+=k*k*delta*table[:,27]
    table[:,14]+=2*k*k*delta*r*table[:,27]
    table[:,17]+=k*k*delta*r*r*table[:,27]
    return table


def stabilize(core,out,metadata):
    archive=out/'coarse_unstabilized'
    if archive.exists():raise RuntimeError('Stabilization already archived; do not repeat it')
    archive.mkdir()
    for file in ('preparation.json','fit_results.json','fit_checkpoint.json','script_at_fit.py'):
        if (out/file).exists():shutil.copy2(out/file,archive/file)
    shutil.copytree(out/'grid',archive/'grid')
    if (out/'fits').exists():shutil.move(str(out/'fits'),str(archive/'fits'))
    for file in ('fit_results.json','fit_checkpoint.json'):
        if (out/file).exists():(out/file).unlink()
    for model in MODELS:
        g=dict(np.load(out/'grid'/f'{model}.npz'))
        for field in ('full','nw'):
            anchors=[]
            for A in (0.,1.,2.):
                p=np.array([1.,A,A*A]);table=g[field]@p;metas=g['meta']@p
                anchors.append(np.stack([change_zero_lag(t,m[1],0.,float(g['f0'])) for t,m in zip(table,metas)]))
            g[field]=amplitude_coefficients(anchors)
        g['unsubtracted_D']=np.asarray(True)
        np.savez_compressed(out/'grid'/f'{model}.npz',**g)
        metadata['models'][model]['grid_sha256']=core.digest(out/'grid'/f'{model}.npz')
    metadata['velocity_variance']='Fixed Gauss-Legendre integral on every natural-spline interval; common exact variance in D subtraction and NLO'
    metadata['original_preparation_sha256']=core.digest(archive/'preparation.json')
    metadata['stabilization_script_sha256']=core.digest(__file__)
    (out/'preparation.json').write_text(json.dumps(core.plain(metadata),indent=2)+'\n')
    shutil.copy2(__file__,out/'script_at_stabilization.py')
    return metadata


def prepare(args,core,paper,record,source,out,spectrum):
    out.mkdir(parents=True,exist_ok=True)
    for folder in ('grid','published','inputs'):(out/folder).mkdir(exist_ok=True)
    for f in ('figure6_absolute.csv','digitization.json'):shutil.copy2(source/'published'/f,out/'published'/f)
    shutil.copy2(__file__,out/'script_at_prepare.py');shutil.copy2(PROJECT/'examples/folps_loop_probe.c',out/'probe_at_prepare.c')
    nodes=np.linspace(args.alpha_min,args.alpha_max,round((args.alpha_max-args.alpha_min)/args.alpha_step)+1)
    assert np.min(abs(nodes-1))<1e-12
    metadata=dict(cosmology=record['cosmology'],gravity={m:record['gravity'][m] for m in MODELS},
        source=str(source),source_metadata_sha256=core.digest(source/'comparison.json'),input=record['input'],input_sha256=record['input_sha256'],
        probe=str(args.probe.resolve()),probe_sha256=core.digest(args.probe),script_sha256=core.digest(__file__),
        alpha_bounds=[float(nodes[0]),float(nodes[-1])],amplitude_bounds=[0.,3.],alpha_nodes=nodes.tolist(),IR=IR,
        definition='P_GR,test=N P_GR,nw(k) [1+A_w O_GR(k/alpha)], O_GR=P_GR/P_GR,nw-1',
        normalization='N preserves the reference GR sigma8 at z=0; not a free amplitude parameter',
        reference_sigma8_z0=float(np.sqrt(spectrum.reference_integral)),
        sharing='One alpha and A_w for both gravity models and both halo bins; nuisance coefficients may be separate or shared per halo',
        split='Fixed GR no-wiggle seed multiplied by each fixed MG growth boost; no re-filtering that could absorb A_w',
        models={})
    np.savetxt(out/'inputs/GR_seed_and_smooth.txt',np.c_[spectrum.k,spectrum.pk,spectrum.nw,spectrum.osc],header='k P_GR P_GR_nw O_GR',fmt='%.17e')
    with tempfile.TemporaryDirectory(prefix='fkpt2-bao-grid-') as temp:
        temp=Path(temp)
        for model in MODELS:
            full0,nw0=spectrum.powers(model,1.,0.,normalized=False)
            base=probe(args,record,model,(spectrum.k,full0),(spectrum.k,nw0),temp)
            np.testing.assert_allclose(base['linear'][:,2:4],spectrum.linears[model][:,2:4],rtol=4e-14)
            const=paper.sigma_constants(SimpleNamespace(linear=base['linear'],f0=spectrum.f0[model]),bao=105.)
            grids={key:[] for key in ('full','nw','meta')}
            for i,alpha in enumerate(nodes):
                anchors=[base]
                for amplitude in (1.,2.):
                    full,smooth=spectrum.powers(model,float(alpha),amplitude,normalized=False)
                    anchors.append(probe(args,record,model,(spectrum.k,full),(spectrum.k,smooth),temp))
                for key in grids:grids[key].append(amplitude_coefficients([a[key] for a in anchors]))
                if i%5==0:print('Grid:',model,i+1,'/',len(nodes),'alpha',alpha,flush=True)
            np.savez_compressed(out/'grid'/f'{model}.npz',nodes=nodes,k=base['full'][:,0],
                **{key:np.asarray(value) for key,value in grids.items()},linear=spectrum.linears[model],smooth=spectrum.smooth[model],
                f0=spectrum.f0[model],Sigma2=const['Sigma2'],deltaSigma2=const['deltaSigma2'])
            metadata['models'][model]=dict(grid_sha256=core.digest(out/'grid'/f'{model}.npz'),f0=spectrum.f0[model],
                native_time_coefficients=base['meta'][6:].tolist(),IR_Sigma2=const['Sigma2'],IR_deltaSigma2=const['deltaSigma2'])
    (out/'preparation.json').write_text(json.dumps(core.plain(metadata),indent=2)+'\n')
    return metadata


def model_template(core,paper,fixedfit,full,nw,linear,f0,constants):
    result=SimpleNamespace(kfunctions=full,kfunctions_nw=nw,linear=linear,f0=f0)
    zero=dict(alpha0=0.,alpha2=0.,alpha4=0.,ctilde=0.,pshotp=0.)
    m=dict(k=full[:,0],mu=np.linspace(0.,1.,129),linear=linear,f0=np.asarray(f0),
        sigma=np.array([constants[x] for x in ('sigma2v','Sigma2','deltaSigma2')]))
    for mu,w,prefix in ((m['mu'],None,'angular_'),(*np.polynomial.legendre.leggauss(16),'')):
        base=core.coefficients([paper.reconstruct(result,{**zero,**core.biases(b,d)},rate='fk',constants=constants,angular_mu=mu)[0][:,1:] for b,d in core.POINTS])
        eft=fixedfit.angular_response(paper,result,core.biases(1.,0.),constants,mu,'fk')[:,:,:3]
        nlo=core.c_coefficients([fixedfit.angular_response(paper,result,core.biases(b,0.),constants,mu,'fk')[:,:,3] for b in (1.,2.,3.)])
        if w is not None:base=core.project(base,mu,w);eft=core.project(eft,mu,w);nlo=core.project(nlo,mu,w)
        m[prefix+'base_fk']=base;m[prefix+'eft_fk']=eft;m[prefix+'nlo_fk']=nlo
    return m


def bias_loop_coefficients(table,f0):
    """Co-evolution expansion, polynomial in [1,b1,b2,b1²,b1*b2,b2²] and mu²."""
    H=np.zeros((len(table),6,5));s=-4/7;t=32/315
    # Native loop-column order is fixed by fkpt2.column_names('kfunctions').
    dd=table[:,1]+table[:,4];dt=table[:,2]+table[:,5];tt=table[:,3]+table[:,6]
    pbs,pb2s,pss,sig=table[:,20],table[:,22],table[:,23],table[:,26]
    H[:,0,0]=s*s*pss
    H[:,1,0]=-2*s*pbs-2*s*s*pss-2*t*sig
    H[:,2,0]=-2*s*pb2s
    H[:,3,0]=dd+2*s*pbs+s*s*pss+2*t*sig
    H[:,4,0]=2*table[:,19]+2*s*pb2s
    H[:,5,0]=table[:,21]
    H[:,0,1]=-2*f0*s*table[:,25]-2*t*table[:,28]*sig
    H[:,1,1]=2*f0*(dt+s*table[:,25])+2*t*table[:,28]*sig
    H[:,2,1]=2*f0*table[:,24]
    H[:,0,2]=f0*f0*tt
    H[:,3,1]+=f0*table[:,7]+f0*f0*table[:,12]
    H[:,1,1]+=f0*f0*table[:,8]
    H[:,1,2]+=f0*f0*table[:,9]+f0**3*table[:,14]
    H[:,1,3]+=f0**3*table[:,15]
    H[:,0,2]+=f0**3*table[:,10]+f0**4*table[:,16]
    H[:,0,3]+=f0**3*table[:,11]+f0**4*table[:,17]
    H[:,3,2]+=f0*f0*table[:,13]
    H[:,0,4]+=f0**4*table[:,18]
    return H


def fast_template(core,full,nw,linear,f0,constants,with_angular=True,fog_variance=0.,nmu=16,angular_mu=None):
    if not np.isfinite(fog_variance) or fog_variance<0:raise ValueError('Require finite nonnegative FoG displacement variance')
    k=full[:,0,None];f=full[:,28,None]
    hf=bias_loop_coefficients(full,f0);hn=bias_loop_coefficients(nw,f0)
    m=dict(k=k[:,0],mu=np.linspace(0.,1.,129) if angular_mu is None else np.asarray(angular_mu),linear=linear,f0=np.asarray(f0))
    grids=[(*np.polynomial.legendre.leggauss(nmu),'')]
    if with_angular:grids.append((m['mu'],None,'angular_'))
    for mu,w,prefix in grids:
        u=mu[None,:]**2;U=np.stack([mu**(2*i) for i in range(5)])
        lf=np.einsum('kbt,tm->kmb',hf,U);ln=np.einsum('kbt,tm->kmb',hn,U)
        S=(1+u*f*(2+f))*constants['Sigma2']+u*f*f*(u-1)*constants['deltaSigma2']
        E=np.exp(-k*k*S);mixed=E*full[:,27,None]+(1-E)*nw[:,27,None]
        tree=nw[:,27,None]+E*(full[:,27,None]-nw[:,27,None])*(1+k*k*S)
        base=ln+E[:,:,None]*(lf-ln)
        base[:,:,0]+=(u*f)**2*tree;base[:,:,1]+=2*u*f*tree;base[:,:,3]+=tree
        eft=np.stack([k*k*mixed*eval_legendre(ell,mu)[None,:] for ell in (0,2,4)],axis=-1)
        C=(mu[None,:]*k*f0)**4*constants['sigma2v']**2*mixed
        nlo=np.stack((C*(u*f)**2,C*2*u*f,C),axis=-1)
        # Phenomenological FoG acts on clustering. Constant shot noise is
        # added by core.Problem/core.spectrum outside these templates.
        if fog_variance:
            damp=np.exp(-fog_variance*k*k*u)[:,:,None]
            base*=damp;eft*=damp;nlo*=damp
        if w is not None:base=core.project(base,mu,w);eft=core.project(eft,mu,w);nlo=core.project(nlo,mu,w)
        m[prefix+'base_fk']=base;m[prefix+'eft_fk']=eft;m[prefix+'nlo_fk']=nlo
    return m


def interpolate_array(x,a,q):
    idx=np.clip(np.searchsorted(x,q)-1,0,len(x)-2);w=(q-x[idx])/(x[idx+1]-x[idx])
    w=w.reshape((len(q),)+(1,)*(a.ndim-1))
    return a[idx]*(1-w)+a[idx+1]*w


def case_from_model(core,model,reference,with_angular):
    q=reference['q'];k=model['k'];case=dict(reference)
    def pack(term):
        a=interpolate_array(k,model[term+'_fk'],q)
        return np.concatenate((q[:,None]*a[:,0],q[:,None]*a[:,1]))
    case.update(base=pack('base'),eft=pack('eft'),nlo=pack('nlo'),model=model)
    if with_angular:
        aq=np.linspace(.04,.17,129);norm=np.interp(aq,model['linear'][:,0],model['linear'][:,1])
        a={t:(interpolate_array(k,model['angular_'+t+'_fk'],aq)/norm[:,None,None]).reshape(-1,model['angular_'+t+'_fk'].shape[-1]) for t in ('base','eft','nlo')}
        a['shot']=np.broadcast_to(1/norm[:,None],(129,129)).ravel();case['angular']=a
    return case


class Emulator:
    def __init__(self,out,spectrum,core,paper,fixedfit):
        self.spectrum=spectrum;self.core=core;self.paper=paper;self.fixedfit=fixedfit;self.grids={};self.splines={};self.cache=OrderedDict()
        for model in MODELS:
            g=dict(np.load(out/'grid'/f'{model}.npz'));self.grids[model]=g
            self.splines[model]={k:CubicSpline(g['nodes'],g[k],axis=0) for k in ('full','nw','meta')}
    def tables(self,model,alpha,amplitude):
        g=self.grids[model];powers=np.array([1.,amplitude,amplitude**2]);norm=self.spectrum.norm(alpha,amplitude)
        values={key:self.splines[model][key](alpha)@powers for key in ('full','nw','meta')}
        for key in ('full','nw'):
            t=values[key];t[:,0]=g['k'];t[:,1:27]*=norm**2;t[:,27]*=norm;t[:,28]=g['full'][0,:,28,0];t[:,29]=float(g['f0'])
        linear=g['linear'].copy();linear[:,1],linear[:,4]=self.spectrum.powers(model,alpha,amplitude)
        sigma=self.spectrum.velocity_variance(model,alpha,amplitude) if bool(g.get('unsubtracted_D',False)) else float(values['meta'][1]*norm)
        if bool(g.get('unsubtracted_D',False)):
            for key in ('full','nw'):values[key]=change_zero_lag(values[key],0.,sigma,float(g['f0']))
        const=dict(sigma2v=sigma,Sigma2=float(g['Sigma2']*norm),deltaSigma2=float(g['deltaSigma2']*norm))
        return values['full'],values['nw'],linear,float(g['f0']),const
    def models(self,alpha,amplitude,with_angular=True):
        key=(float(alpha),float(amplitude),bool(with_angular))
        if key in self.cache:
            self.cache.move_to_end(key);return self.cache[key]
        models={m:fast_template(self.core,*self.tables(m,alpha,amplitude),with_angular=with_angular) for m in MODELS}
        self.cache[key]=models
        while len(self.cache)>6:self.cache.popitem(last=False)
        return models


class Joint:
    def __init__(self,emulator,core,paper,rows,choice,shared):
        self.e=emulator;self.core=core;self.choice=choice;self.shared=shared
        self.free={'baseline':[],'dilation':[0],'amplitude':[1],'both':[0,1]}[choice]
        self.nspec=len(self.free)
        self.specs=[(h,MODELS) for h in HALOS] if shared else [(h,(m,)) for h in HALOS for m in MODELS]
        base=emulator.models(1.,1.,True)
        self.refs={(h,m):core.data_case(paper,m,base[m],rows,h,.04,.17,65) for h in HALOS for m in MODELS}
        self.offsets=[];self.active=[];low=[];high=[];start=self.nspec
        for h,names in self.specs:
            p=core.Problem([self.refs[h,m] for m in names],nonnegative_shot=False)
            self.offsets.append(slice(start,start+p.size));start+=p.size
            self.active.append([x.copy() for x in p.active]);low.extend(p.lower);high.extend(p.upper)
        self.lower=np.r_[[emulator.grids['F6']['nodes'][0] if i==0 else 0. for i in self.free],low]
        self.upper=np.r_[[emulator.grids['F6']['nodes'][-1] if i==0 else 3. for i in self.free],high]
        self.size=start;self.cache=OrderedDict()
        ps=self.states(np.ones(self.nspec),False)
        self.y=np.concatenate([p.y for p in ps]);self.error=np.concatenate([p.error for p in ps])

    def spectral(self,z):
        s=np.ones(2)
        if self.free:s[self.free]=z[:self.nspec]
        return float(s[0]),float(s[1])

    def states(self,z,angular):
        alpha,amplitude=self.spectral(z);key=(alpha,amplitude,bool(angular))
        if key in self.cache:self.cache.move_to_end(key);return self.cache[key]
        models=self.e.models(alpha,amplitude,with_angular=angular)
        cases={(h,m):case_from_model(self.core,models[m],self.refs[h,m],angular) for h in HALOS for m in MODELS}
        problems=[]
        for i,(h,names) in enumerate(self.specs):
            p=self.core.Problem([cases[h,m] for m in names],nonnegative_shot=False)
            p.active=[x.copy() for x in self.active[i]];problems.append(p)
        self.cache[key]=problems
        while len(self.cache)>7:self.cache.popitem(last=False)
        return problems

    def values(self,z,angular=False,dense=False):
        return np.concatenate([p.evaluate(np.asarray(z[sl]),angular=angular,dense=dense)[0] for p,sl in zip(self.states(z,angular),self.offsets)])

    def jac(self,z,angular=False,dense=False):
        states=self.states(z,angular)
        blocks=[p.evaluate(np.asarray(z[sl]),angular=angular,dense=dense)[1] for p,sl in zip(states,self.offsets)]
        J=np.zeros((sum(len(a) for a in blocks),self.size));start=0
        for sl,b in zip(self.offsets,blocks):J[start:start+len(b),sl]=b;start+=len(b)
        for i,which in enumerate(self.free):
            step=5e-7 if which==0 else 2e-5
            plus=np.asarray(z).copy();minus=plus.copy()
            plus[i]=min(self.upper[i],z[i]+step);minus[i]=max(self.lower[i],z[i]-step)
            J[:,i]=(self.values(plus,angular,dense)-self.values(minus,angular,dense))/(plus[i]-minus[i])
        return J

    def residual(self,z):return (self.values(z)-self.y)/self.error
    def jacobian(self,z):return self.jac(z)/self.error[:,None]
    def angular(self,z):return self.values(z,angular=True)
    def angular_jac(self,z):return self.jac(z,angular=True)

    def initial(self,pair,blocks,jitter=0,positive=False):
        z=np.zeros(self.size)
        if self.free:z[:self.nspec]=np.asarray(pair)[self.free]
        for i,(p,sl) in enumerate(zip(self.states(z,positive),self.offsets)):
            bs=np.asarray(blocks[i])[:2*p.n].copy()
            if jitter:bs[::2]*=1.03;bs[1::2]=jitter
            z[sl]=p.conditional(bs,positive=positive)
        return z

    def refine(self,z):
        added=0;minimum=np.inf
        for i,(p,sl) in enumerate(zip(self.states(z,True),self.offsets)):
            n,amin=self.core.refine_angular(p,np.asarray(z[sl]));added+=n;minimum=min(minimum,amin)
            self.active[i]=[x.copy() for x in p.active]
        if added:self.cache.clear()
        return added,float(minimum)

    def describe(self,fit):
        z=np.asarray(fit['z']);alpha,amplitude=self.spectral(z);groups={};metrics={h:{} for h in HALOS}
        for (h,names),p,sl in zip(self.specs,self.states(z,True),self.offsets):
            f=self.core.metrics(p,{'z':z[sl],'loss':float(np.sum(p.residual(z[sl])**2))})
            groups[h+'/'+','.join(names)]=f
            for m,v in f['metrics'].items():metrics[h][m]={**v,'nuisance':f['nuisance']}
        return {**fit,'spectral':dict(alpha_bao=alpha,wiggle_amplitude=amplitude,normalization=self.e.spectrum.norm(alpha,amplitude)),
            'loss':float(np.sum(self.residual(z)**2)),'groups':groups,'metrics':metrics,
            'angular_minimum_over_PL':min(v['angular_minimum_over_PL'] for v in groups.values()),
            'amplitude_near_zero':amplitude<1e-4,'boundary_parameters':[str(i) for i in range(self.nspec) if min(z[i]-self.lower[i],self.upper[i]-z[i])<1e-4]}


def baseline_fit(joint,record,count):
    unrestricted=[];positive=[]
    for (h,names),p in zip(joint.specs,joint.states(np.zeros(joint.size),True)):
        prior={m:[record['nuisance'][h]['b1'],record['nuisance'][h]['b2']] for m in names}
        best,found=joint.core.fit_unrestricted(p,prior,max(24,count),1701)
        good=[v for v in found if v['success']];assert good;best=min(good,key=lambda v:v['loss'])
        unrestricted.append(best['z'])
        best,found=joint.core.fit_positive(p,prior,best,count=10)
        good=[v for v in found if v['success']];assert good;best=min(good,key=lambda v:v['loss']);positive.append(best['z'])
    return (dict(z=np.concatenate(unrestricted),success=True,message='Independent block multistart optima'),
        dict(z=np.concatenate(positive),success=True,message='Independent angular-positive block optima'))


def fit_joint(joint,baseline,previous,count):
    baseline_blocks=[np.asarray(g['z']) for g in baseline['groups'].values()]
    pairs=[(1.,1.),(.97,.7),(1.03,.7),(.94,1.3),(1.06,1.3),(1.,.3),(1.,2.),(1.10,.5),(.90,1.5),(.99,1.8),(1.04,.4),(.87,2.5)]
    if joint.choice=='both':
        for choice in ('dilation','amplitude'):
            f=previous[choice]['nonnegative_power_signed'];s=f['spectral'];pairs.insert(0,(s['alpha_bao'],s['wiggle_amplitude']))
    seen=set();seeds=[]
    for i,pair in enumerate(pairs):
        key=tuple(np.asarray(pair)[joint.free])
        if key in seen:continue
        seen.add(key);seeds.append(joint.initial(pair,baseline_blocks,jitter=0 if i<6 else (-2 if i%2 else 2)))
    sobol=qmc.Sobol(max(1,joint.nspec),scramble=True,seed=2071).random_base2(5)
    for row in sobol:
        if len(seeds)>=count:break
        pair=np.ones(2)
        for i,which in enumerate(joint.free):pair[which]=joint.lower[i]+row[i]*(joint.upper[i]-joint.lower[i])
        seeds.append(joint.initial(pair,baseline_blocks))
    found=[]
    for i,z in enumerate(seeds[:count]):
        sol=least_squares(joint.residual,z,jac=joint.jacobian,bounds=(joint.lower,joint.upper),x_scale='jac',
            ftol=2e-10,xtol=2e-10,gtol=2e-7,max_nfev=500)
        found.append(dict(z=sol.x,loss=float(np.sum(joint.residual(sol.x)**2)),success=bool(sol.success),message=sol.message,
            evaluations=sol.nfev,optimality=float(sol.optimality),start=i))
        print('LS start',joint.choice,joint.shared,i+1,'loss',found[-1]['loss'],'BAO',joint.spectral(sol.x),flush=True)
    good=[v for v in found if v['success']];assert good
    un=min(good,key=lambda v:v['loss']);un={**un,'multistart':found}
    candidates=[]
    starts=sorted(good,key=lambda v:v['loss'])[:5]
    starts.append(dict(z=joint.initial((1.,1.),baseline_blocks)))
    for i,seed in enumerate(starts):
        pair=joint.spectral(seed['z']);blocks=[np.asarray(seed['z'][s]) for s in joint.offsets]
        z=joint.initial(pair,blocks,positive=True)
        for refinement in range(8):
            sol=minimize(lambda x:float(np.sum(joint.residual(x)**2)/(2*len(joint.y))),z,
                jac=lambda x:joint.jacobian(x).T@joint.residual(x)/len(joint.y),method='SLSQP',
                bounds=list(zip(joint.lower,joint.upper)),constraints={'type':'ineq','fun':joint.angular,'jac':joint.angular_jac},
                options=dict(ftol=2e-9,maxiter=600))
            z=sol.x;added,minimum=joint.refine(z)
            if not added:break
        if minimum>=-2e-7:
            candidates.append(dict(z=z.copy(),loss=float(np.sum(joint.residual(z)**2)),success=bool(sol.success),message=sol.message,
                angular_minimum_over_PL=minimum,iterations=sol.nit,refinement=refinement,start=i))
        print('Positive start',joint.choice,joint.shared,i+1,'success',sol.success,'BAO',joint.spectral(z),flush=True)
    good=[v for v in candidates if v['success']];assert good
    pos=min(good,key=lambda v:v['loss']);pos={**pos,'multistart':candidates}
    return un,pos


def derivative_check(joint,z):
    z=np.asarray(z);J=joint.jac(z);fd=np.zeros_like(J)
    for i in range(joint.size):
        h=(2.5e-7 if joint.free[i]==0 else 1e-5) if i<joint.nspec else 2e-5*max(1.,abs(z[i]))
        plus=z.copy();minus=z.copy()
        plus[i]=min(joint.upper[i],z[i]+h);minus[i]=max(joint.lower[i],z[i]-h)
        fd[:,i]=(joint.values(plus)-joint.values(minus))/(plus[i]-minus[i])
    error=float(np.max(abs(fd-J)/np.maximum(1.,abs(J))));assert error<2e-5,error
    return error


def fit_all(args,core,paper,emulator,metadata,out):
    if (out/'fit_results.json').exists():raise RuntimeError('Completed fits exist; select plot/validate or a new directory')
    rows=paper.read_rows(out/'published/figure6_absolute.csv');record=json.loads((Path(metadata['source'])/'comparison.json').read_text())
    data=dict(preparation_sha256=core.digest(out/'preparation.json'),source_sha256=core.digest(__file__),fits={},derivative_checks={},
        fit_range=[.04,.17],samples_per_multipole=65,starts=args.starts,normalization='Reference GR sigma8(z=0) held fixed',
        gravity=metadata['gravity'],cosmology=metadata['cosmology'],IR=IR,nonlinear_global_optimality_proven=False)
    for nuisance_policy,shared in (('separate_nuisance',False),('shared_nuisance_per_halo',True)):
        data['fits'][nuisance_policy]={}
        baseline=None
        for choice in SPECTRAL_CASES:
            joint=Joint(emulator,core,paper,rows,choice,shared)
            if choice=='baseline':un,pos=baseline_fit(joint,record,args.starts)
            else:un,pos=fit_joint(joint,baseline,data['fits'][nuisance_policy],args.starts)
            results={'unrestricted_signed':joint.describe(un),'nonnegative_power_signed':joint.describe(pos)}
            data['fits'][nuisance_policy][choice]=results
            if choice=='baseline':baseline=results['nonnegative_power_signed']
            else:
                assert results['nonnegative_power_signed']['loss']<=baseline['loss']+1e-3,(nuisance_policy,choice)
            data['derivative_checks'][nuisance_policy+'/'+choice]=derivative_check(joint,pos['z'])
            for policy,f in results.items():
                params=f['spectral'];models=emulator.models(params['alpha_bao'],params['wiggle_amplitude'],True)
                for h in HALOS:
                    for m in MODELS:
                        v=f['metrics'][h][m];b=v['biases'];nu=v['nuisance']
                        table=core.spectrum(models[m],b['b1'],b['b2'],np.linalg.solve(core.TRANSFORM,np.array([nu[key] for key in core.NAMES])))
                        folder=out/'fits'/nuisance_policy/choice/policy/h;folder.mkdir(parents=True,exist_ok=True)
                        np.savetxt(folder/f'{m}.txt',table,header='k P0 P2 P4',fmt='%.15e')
            print('Finished fit:',nuisance_policy,choice,results['nonnegative_power_signed']['spectral'],'loss',results['nonnegative_power_signed']['loss'],flush=True)
            (out/'fit_checkpoint.json').write_text(json.dumps(core.plain(data),indent=2)+'\n')
    data=core.plain(data);(out/'fit_results.json').write_text(json.dumps(data,indent=2)+'\n')
    shutil.copy2(__file__,out/'script_at_fit.py')


def validate(args,core,paper,record,emulator,metadata,out):
    """Fresh native loops and an independent RSD assembly, including off-grid points."""
    data=json.loads((out/'fit_results.json').read_text());spectrum=emulator.spectrum
    assert core.digest(out/'preparation.json')==data['preparation_sha256']
    assert core.digest(out/'script_at_fit.py')==data['source_sha256']
    assert core.digest(Path(metadata['source'])/'comparison.json')==metadata['source_metadata_sha256']
    for m in MODELS:assert core.digest(out/'grid'/f'{m}.npz')==metadata['models'][m]['grid_sha256']
    points={(1.,1.):[],(.9321,.63):[],(1.0873,1.71):[],(1.0173,0.):[]}
    for sharing,cases in data['fits'].items():
        for choice,policies in cases.items():
            for policy,f in policies.items():
                assert f['success']
                if policy=='nonnegative_power_signed':assert f['angular_minimum_over_PL']>=-2e-7
                pair=tuple(f['spectral'][x] for x in ('alpha_bao','wiggle_amplitude'))
                points.setdefault(pair,[]).append((sharing,choice,policy,f))
    result=dict(fit_sha256=core.digest(out/'fit_results.json'),preparation_sha256=core.digest(out/'preparation.json'),
        script_sha256=core.digest(__file__),probe_sha256=core.digest(args.probe),checks={},
        definition='Direct native loops with the same fixed high-accuracy velocity variance; independent paper.reconstruct RSD assembly',
        angular_domain='Nonnegative control checked on 129 k x 129 mu nodes over the fit interval only')
    norm_errors=[]
    with tempfile.TemporaryDirectory(prefix='fkpt2-bao-check-') as temp:
        for (alpha,A),fits in points.items():
            for model in MODELS:
                full,nw=spectrum.powers(model,alpha,A)
                direct=probe(args,record,model,(spectrum.k,full),(spectrum.k,nw),Path(temp),nk=21)
                ef,en,linear,f0,const=emulator.tables(model,alpha,A)
                growth=float(np.max(abs(direct['linear'][:,2:4]/spectrum.linears[model][:,2:4]-1)))
                assert growth<4e-14
                np.testing.assert_allclose(direct['linear'][:,1],full,rtol=3e-14)
                np.testing.assert_allclose(direct['linear'][:,4],nw,rtol=3e-14)
                actual={key:change_zero_lag(direct[key],direct['meta'][1],const['sigma2v'],f0) for key in ('full','nw')}
                sel=(ef[::15,0]>=.04)&(ef[::15,0]<=.17)
                loop_error=max(float(np.max(abs(pred[::15,1:28]-actual[key][:,1:28])[sel]/actual[key][sel,27,None]))
                    for key,pred in (('full',ef),('nw',en)))
                assert loop_error<2e-7,(model,alpha,A,loop_error)
                independent=paper.sigma_constants(SimpleNamespace(linear=direct['linear'],f0=f0),bao=105.)
                integral_error=max(abs(independent[x]/const[x]-1) for x in const)
                assert integral_error<1e-11,integral_error
                check=dict(alpha_bao=alpha,wiggle_amplitude=A,max_loop_error_over_PL=loop_error,
                    max_growth_relative_change=growth,max_displacement_integral_relative_error=integral_error,multipoles={})
                native=SimpleNamespace(kfunctions=actual['full'],kfunctions_nw=actual['nw'],linear=direct['linear'],f0=f0)
                for sharing,choice,policy,f in fits:
                    for h in HALOS:
                        v=f['metrics'][h][model];b=v['biases'];nu=v['nuisance']
                        theta=np.linalg.solve(core.TRANSFORM,np.array([nu[key] for key in core.NAMES]))
                        expected=core.spectrum(emulator.models(alpha,A,False)[model],b['b1'],b['b2'],theta)[::15]
                        independent_mp=paper.reconstruct(native,{**b,**nu},rate='fk',constants=independent)[0]
                        err=float(np.max(abs(expected[:,1:]-independent_mp[:,1:])[sel]/actual['full'][sel,27,None]))
                        assert err<2e-6,(sharing,choice,policy,h,model,err)
                        check['multipoles']['/'.join((sharing,choice,policy,h))]=err
                result['checks'][f'{model}/{alpha:.12g}/{A:.12g}']=check
            # Independently integrate the normalized GR seed on the same natural spline.
            gr=spectrum.norm(alpha,A)*spectrum.nw*(1+A*spectrum.wiggle(alpha))
            norm_error=abs(float(spectrum.weights@CubicSpline(spectrum.k,gr,bc_type='natural')(spectrum.q))/spectrum.reference_integral-1)
            assert norm_error<2e-13
            norm_errors.append(norm_error)
    # Validate the analytic co-evolution accelerator against six full RSD anchor evaluations.
    accelerator={}
    for model in MODELS:
        tables=emulator.tables(model,1.0343641605758782,.8558814980328739)
        slow=model_template(core,paper,emulator.fixedfit,*tables);fast=fast_template(core,*tables)
        b,d=1.63,-.72;theta=np.array([31.,-9.,5.,-.8,-1200.])
        expected=core.spectrum(slow,b,d,theta);actual=core.spectrum(fast,b,d,theta)
        error=float(np.max(abs(expected[:,1:]-actual[:,1:])/tables[0][:,27,None]))
        assert error<2e-9,error
        accelerator[model]=error
        f,n=spectrum.powers(model,1.,1.)
        np.testing.assert_allclose(f,spectrum.linears[model][:,1],rtol=2e-14)
        f,n=spectrum.powers(model,1.07,0.)
        np.testing.assert_array_equal(f,n)
    result.update(reference_sigma8_z0=np.sqrt(spectrum.reference_integral),max_sigma8_variance_relative_error=max(norm_errors),
        analytic_bias_template_error_over_PL=accelerator,max_fit_jacobian_error=max(data['derivative_checks'].values()))
    result['max_loop_error_over_PL']=max(c['max_loop_error_over_PL'] for c in result['checks'].values())
    result['max_multipole_error_over_PL']=max(e for c in result['checks'].values() for e in c['multipoles'].values())
    (out/'validation.json').write_text(json.dumps(core.plain(result),indent=2)+'\n')
    shutil.copy2(__file__,out/'script_at_validation.py')
    print('Direct validation:',result['max_loop_error_over_PL'],'loops/PL;',result['max_multipole_error_over_PL'],'multipoles/PL',flush=True)


def plot_results(core,paper,emulator,metadata,out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    data=json.loads((out/'fit_results.json').read_text());rows=paper.read_rows(out/'published/figure6_absolute.csv')
    colors={'F6':'#2166ac','Symmetron':'#d6604d'}
    labels={'F6':'F6','Symmetron':'Fast Symmetron'}
    policy='nonnegative_power_signed';q=np.linspace(.04,.17,65)
    summary=[];parameters=[];residuals=[]
    refs={}
    for h in HALOS:
        for m in MODELS:
            for ell in (0,2):
                r=[r for r in rows if r['halo']==h and r['model']==core.REF[m] and int(r['ell'])==ell]
                x=np.array([float(r['k']) for r in r]);y=np.array([float(r['kP']) for r in r])
                refs[h,m,ell]=np.interp(q,x,y)
    for sharing,cases in data['fits'].items():
        for choice,policies in cases.items():
            for p,f in policies.items():
                for h in HALOS:
                    for m in MODELS:
                        v=f['metrics'][h][m]
                        parameters.append(dict(sharing=sharing,case=choice,policy=p,halo=h,model=m,**f['spectral'],**v['biases'],**v['nuisance']))
                        for ell in (0,2):
                            summary.append(dict(sharing=sharing,case=choice,policy=p,halo=h,model=m,ell=ell,**v['P'+str(ell)],loss_all=f['loss']))
                            t=np.loadtxt(out/'fits'/sharing/choice/p/h/f'{m}.txt')
                            pred=q*np.interp(q,t[:,0],t[:,ell//2+1]);ref=refs[h,m,ell]
                            residuals.extend(dict(sharing=sharing,case=choice,policy=p,halo=h,model=m,ell=ell,k=k,paper_kP=y,predicted_kP=pr,residual_percent=100*(pr/y-1)) for k,y,pr in zip(q,ref,pred))
    for filename,table in (('parameters.csv',parameters),('metrics.csv',summary),('residuals.csv',residuals)):
        with (out/filename).open('w',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=list(table[0]));writer.writeheader();writer.writerows(table)
    for sharing,title,suffix in (('separate_nuisance','Separate EFT and shot noise','separate'),('shared_nuisance_per_halo','EFT and shot noise shared per halo bin','shared')):
        fits=data['fits'][sharing];best=fits['both'][policy]['spectral']
        fig,axes=plt.subplots(2,2,figsize=(11.8,7),sharex=True)
        fig.subplots_adjust(top=.77,bottom=.13,left=.08,right=.98,hspace=.16,wspace=.16)
        for j,h in enumerate(HALOS):
            for i,ell in enumerate((0,2)):
                ax=axes[i,j];ax.axhline(0,color='.25',lw=.8)
                for m in MODELS:
                    for choice,style in (('baseline','--'),('both','-')):
                        r=[r for r in residuals if r['sharing']==sharing and r['case']==choice and r['policy']==policy and r['halo']==h and r['model']==m and r['ell']==ell]
                        ax.plot(q,[r['residual_percent'] for r in r],style,color=colors[m],lw=1.8)
                ax.grid(alpha=.2);ax.set_xlim(.04,.17)
                ax.set_ylabel(r'$100(P_%d/P_{%d,\rm paper}-1)$ [%%]'%(ell,ell))
                if i==0:ax.set_title('Halo bin '+h[-1],fontsize=11)
                if i==1:ax.set_xlabel(r'$k\ [h\,{\rm Mpc}^{-1}]$')
        handles=[Line2D([],[],color=colors[m],label=labels[m],lw=2) for m in MODELS]
        handles.extend([Line2D([],[],color='.25',ls='--',label='Original BAO + nuisance refit'),Line2D([],[],color='.25',label='Common BAO + nuisance refit')])
        fig.legend(handles=handles,loc='upper center',bbox_to_anchor=(.5,.94),ncol=2,frameon=False,fontsize=10)
        fig.suptitle(r'$\Omega_m=0.281$, $z=0.5$: '+title,fontsize=13,y=.991)
        fig.text(.5,.836,rf'One pair for both models and bins: $\alpha_{{\rm BAO}}={best["alpha_bao"]:.5f}$, $A_w={best["wiggle_amplitude"]:.5f}$; fixed $\sigma_8$, gravity and co-evolution',ha='center',fontsize=10)
        fig.text(.08,.033,'Signed constant shot noise; total angular power constrained nonnegative on the fit grid. The common BAO fit leaves percent-level residuals.',fontsize=8.5)
        fig.text(.08,.009,'Reference: arXiv:2506.09304v3, Fig. 6 (CC BY 4.0), digitized curves; raster samples have correlated reading errors.',fontsize=8.3)
        for ext in ('png','svg'):fig.savefig(out/f'residuals_{suffix}.{ext}',dpi=180)
        plt.close(fig)
    # Input changes and one-parameter controls make the BAO convention reviewable.
    fig,axes=plt.subplots(1,2,figsize=(11.8,4.5));fig.subplots_adjust(top=.81,bottom=.19,wspace=.26,left=.08,right=.97)
    fits=data['fits']['separate_nuisance'];s=emulator.spectrum
    mask=(s.k>=.025)&(s.k<=.23)
    casecolors={'baseline':'.25','dilation':'#4393c3','amplitude':'#b358a5','both':'#d6604d'}
    caselabel={'baseline':'Original BAO','dilation':'Dilation only','amplitude':'Amplitude only','both':'Both shared BAO parameters'}
    for choice in SPECTRAL_CASES:
        sp=fits[choice][policy]['spectral'];a,A=sp['alpha_bao'],sp['wiggle_amplitude']
        axes[0].plot(s.k[mask],100*A*s.wiggle(a)[mask],label=caselabel[choice],color=casecolors[choice],lw=1.7)
    axes[0].axhline(0,color='.5',lw=.7);axes[0].set_xlabel(r'$k\ [h\,{\rm Mpc}^{-1}]$');axes[0].set_ylabel(r'$100 A_w O_{\rm GR}(k/\alpha_{\rm BAO})$ [%]')
    base=fits['baseline'][policy]['loss'];losses=[fits[c][policy]['loss'] for c in SPECTRAL_CASES]
    bars=axes[1].bar(range(4),np.array(losses)/base*100,color=[casecolors[c] for c in SPECTRAL_CASES],width=.65)
    axes[1].set_xticks(range(4),['Original','Dilation','Amplitude','Both']);axes[1].set_ylabel('Weighted residual sum / original [%]');axes[1].set_ylim(0,115)
    for bar,val in zip(bars,np.array(losses)/base*100):axes[1].text(bar.get_x()+bar.get_width()/2,val+2,f'{val:.1f}%',ha='center',fontsize=10)
    for ax in axes:ax.grid(alpha=.18,axis='y');ax.set_axisbelow(True)
    fig.suptitle('Common input BAO test: fixed cosmology, growth and IR scale',fontsize=13,y=.98)
    fig.legend(*axes[0].get_legend_handles_labels(),loc='upper center',bbox_to_anchor=(.5,.92),ncol=2,frameon=False,fontsize=9)
    fig.text(.08,.055,r'$P_{\rm GR,test}=N P_{\rm GR,nw}(k)[1+A_w O_{\rm GR}(k/\alpha_{\rm BAO})]$; $N$ preserves $\sigma_8(0)$. Each case refits biases, EFT and signed shot noise.',fontsize=9)
    fig.text(.08,.015,'The BAO pair is shared across four targets. These are descriptive raster fits, without a statistical covariance or parameter confidence intervals.',fontsize=8.5)
    for ext in ('png','svg'):fig.savefig(out/f'input_bao_controls.{ext}',dpi=180)
    plt.close(fig)
    write_bao_report(data,metadata,out)
    shutil.copy2(__file__,out/'script_at_plot.py')


def write_bao_report(data,metadata,out):
    policy='nonnegative_power_signed';fits=data['fits']['separate_nuisance'];best=fits['both'][policy]
    a=best['spectral']['alpha_bao'];A=best['spectral']['wiggle_amplitude'];base=fits['baseline'][policy]['loss']
    lines=['Common input BAO test at Omega_m=0.281, z=0.5',
        '='*55,'',
        f'Best common alpha_BAO={a:.9f}, A_w={A:.9f}; normalization N={best["spectral"]["normalization"]:.12f}.',
        f'Weighted residual sum: {base:.6f} -> {best["loss"]:.6f}, a {100*(1-best["loss"]/base):.2f}% reduction.',
        'The phase shift and wiggle suppression help, but leave percent-level oscillatory/shape residuals.',
        'This phenomenological fit does not establish that the paper used an incorrect CLASS spectrum or BAO prescription.','',
        'Definition and fixed quantities',
        '------------------------------',
        metadata['definition'],
        'alpha>1 moves input wiggle features to larger k (argument k/alpha). A_w rescales only the fractional wiggles.',
        'The GR smooth seed is fixed; its wiggle ratio is not re-filtered after modification. Both full and smooth loops are recomputed.',
        'Each gravity model receives its original fixed MG/GR growth boost; the scale-dependent f(k) and D(k) are unchanged.',
        f'Reference GR sigma8(z=0)={metadata["reference_sigma8_z0"]:.10f} is held fixed by N, rather than adding an amplitude fit.',
        'Omega_m=.281, Omega_b=.046, h=.697, n_s=.971, sigma8(0)=.848, z=.5; regenerated CLASS spectrum from the audited comparison.',
        'Gravity fixed: F6 |fR0|=1e-6; fast Symmetron beta0=1, m0=1 h/Mpc, a_ssb=.5.',
        'IR fixed: f(k), Kaiser-weighted compensation, ell_IR=105 h^-1 Mpc, cutoff=.4 h/Mpc, multipole GL16.',
        'The test does not fit an Alcock-Paczynski transformation, the background expansion or an IR damping scale.',
        'b1 and b2 refit separately for every model/halo; bs2=-4(b1-1)/7, b3nl=32(b1-1)/315 at every step.',
        'alpha0, alpha2, alpha4, ctilde and constant pshotp are free; pshotp is signed, alpha0shot=1, alpha2shot=0.',
        'Native ctilde includes its bias-dependent Kaiser factor and the fourth power of sigma_v.',
        'One BAO pair is common to BOTH gravity models and BOTH halo bins. Five nuisance coefficients are either separate or shared per halo.',
        'Bounds: .85<=alpha<=1.15, 0<=A_w<=3, b1>=1e-6; other fit parameters unbounded. No selected spectral optimum is on a search boundary.','',
        'One-parameter controls (separate nuisances, nonnegative total angular power)',
        '------------------------------------------------------------------------',
        'case             alpha_BAO       A_w       residual sum   reduction']
    for name in SPECTRAL_CASES:
        f=fits[name][policy];s=f['spectral']
        lines.append(f'{name:16s} {s["alpha_bao"]:11.7f} {s["wiggle_amplitude"]:10.7f} {f["loss"]:14.5f} {100*(1-f["loss"]/base):8.2f}%')
    lines+=['','Per-target RMS percent residuals, original BAO -> both free (separate nuisances)',
        '----------------------------------------------------------------------------']
    for h in HALOS:
        for m in MODELS:
            old=fits['baseline'][policy]['metrics'][h][m];new=best['metrics'][h][m]
            lines.append(f'{h:7s} {m:10s}: P0 {old["P0"]["rms_percent"]:.5f} -> {new["P0"]["rms_percent"]:.5f}%; P2 {old["P2"]["rms_percent"]:.5f} -> {new["P2"]["rms_percent"]:.5f}%; max|P0/P2| {new["P0"]["max_absolute_percent"]:.4f}/{new["P2"]["max_absolute_percent"]:.4f}%.')
    lines+=['','Sharing EFT and shot noise','--------------------------']
    for choice in ('baseline','both'):
        s=data['fits']['shared_nuisance_per_halo'][choice][policy]
        separate=fits[choice][policy]
        lines.append(f'{choice}: separate residual sum={separate["loss"]:.6f}; shared={s["loss"]:.6f} ({100*(s["loss"]/separate["loss"]-1):.2f}% higher). Shared BAO pair={s["spectral"]}.')
    lines+=['A common BAO correction does not make the F6 and fast-Symmetron nuisance values interchangeable in this descriptive fit.','',
        'Unrestricted signed-power control','---------------------------------']
    for choice in SPECTRAL_CASES:
        f=fits[choice]['unrestricted_signed'];s=f['spectral']
        lines.append(f'{choice}: alpha={s["alpha_bao"]:.8f}, A_w={s["wiggle_amplitude"]:.8f}, residual sum={f["loss"]:.6f}, min P(k,mu)/PL={f["angular_minimum_over_PL"]:.6g}.')
    lines+=['','Validation and limits','---------------------',
        'Fit interval .04<=k<=.17 h/Mpc; 65 uniformly spaced k samples per multipole. Paper Fig. 6 supplies P0 and P2, not P4.',
        'Weights use the original digitized kP pixel scale. Raster samples are correlated; the residual sum is not a statistical chi-square.',
        'Multistart searches find repeatable local optima; global optimality and parameter confidence intervals are not claimed.',
        'Nonnegative total P(k,mu) controls use a 129 x 129 grid over the fit interval only; unrestricted signed results are retained.',
        'Alpha interpolation uses 61 native loop nodes with step .005; amplitude uses exact quadratic loop responses at fixed alpha.',
        'A fixed GL16 integral on each natural-spline interval replaces rough adaptive sigma_v integration in this comparison.',
        'D-function zero-lag pieces are restored before interpolation and subtracted with that same high-accuracy variance; NLO uses it too.',
        'The production solver defaults are unchanged. The archived coarse_unstabilized run is a numerical control, not the reported result.']
    if (out/'validation.json').exists():
        v=json.loads((out/'validation.json').read_text())
        lines.extend([f'Fresh direct checks: max loop error/PL={v["max_loop_error_over_PL"]:.3e}, max fitted multipole error/PL={v["max_multipole_error_over_PL"]:.3e}.',
            f'Max fit-Jacobian relative-to-max(1,|J|) error={v["max_fit_jacobian_error"]:.3e}. Growth remains fixed; normalization and analytic co-evolution templates pass independent checks.'])
    lines+=['','Files: parameters.csv; metrics.csv; residuals.csv; fit_results.json; validation.json; fits/ (k P0 P2 P4); grid/; source/probe snapshots.',
        'Figures: residuals_separate.png/.svg, residuals_shared.png/.svg, input_bao_controls.png/.svg.',
        'Reference: Gerardo et al., arXiv:2506.09304v3, Figure 6 (CC BY 4.0). Targets retain their original raster provenance.','']
    (out/'report.txt').write_text('\n'.join(lines))


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--input-directory',type=Path,default=PROJECT/'Output_Symmetron_IR_audited_inputs_Om0281_z05')
    ap.add_argument('--output',type=Path,default=PROJECT/'Output_Symmetron_BAO_fits_Om0281_z05')
    ap.add_argument('--probe',type=Path,default=Path('/tmp/fkpt2-bao-loop-probe'))
    ap.add_argument('--backend-path',type=Path)
    ap.add_argument('--threads',type=int,default=4)
    ap.add_argument('--alpha-min',type=float,default=.85)
    ap.add_argument('--alpha-max',type=float,default=1.15)
    ap.add_argument('--alpha-step',type=float,default=.005)
    ap.add_argument('--starts',type=int,default=12)
    ap.add_argument('--stage',choices=('prepare','stabilize','fit','validate','plot','all'),default='all')
    args=ap.parse_args();source=args.input_directory.resolve();out=args.output.resolve()
    if out==source or source in out.parents or out in source.parents:ap.error('Use distinct non-nested directories')
    sys.path.insert(0,str(args.backend_path.resolve() if args.backend_path else PROJECT/'python'))
    fkpt2=importlib.import_module('fkpt2');core=importlib.import_module('refit_symmetron_biases');paper=importlib.import_module('reproduce_symmetron_paper')
    fixedfit=importlib.import_module('fit_symmetron_full_paper')
    record=json.loads((source/'comparison.json').read_text());assert record['cosmology']['Om']==.281
    assert core.digest(record['input'])==record['input_sha256']
    spectrum=Spectrum(source,record,paper)
    if args.stage in ('prepare','all'):
        if (out/'preparation.json').exists():ap.error('Prepared output exists; select another stage or directory')
        metadata=prepare(args,core,paper,record,source,out,spectrum)
    else:metadata=json.loads((out/'preparation.json').read_text())
    assert Path(metadata['source']).resolve()==source
    assert core.digest(source/'comparison.json')==metadata['source_metadata_sha256']
    assert metadata['input_sha256']==record['input_sha256']
    if args.stage in ('stabilize','all'):metadata=stabilize(core,out,metadata)
    emulator=Emulator(out,spectrum,core,paper,fixedfit)
    if args.stage in ('fit','all'):fit_all(args,core,paper,emulator,metadata,out)
    if args.stage in ('validate','all'):validate(args,core,paper,record,emulator,metadata,out)
    if args.stage in ('plot','all'):plot_results(core,paper,emulator,metadata,out)
    print('Saved BAO input tests to',out,flush=True)


if __name__=='__main__':main()

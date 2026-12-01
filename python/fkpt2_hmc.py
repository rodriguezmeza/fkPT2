"""Native emulator gradients and reversible HMC / slice-NUTS kernels.

No automatic-differentiation framework is needed. The C vector-Jacobian
product differentiates the actual portable model, including folded whitening.
Slice NUTS follows Hoffman & Gelman (2014), Algorithm 6. The optional outer
Metropolis correction permits a reversible surrogate kernel to target a
different endpoint density, including the existing direct-fallback hybrid.
"""
from __future__ import annotations

import ctypes as ct
from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np


class _Info(ct.Structure):
    _fields_=[('parameters',ct.c_size_t),('outputs',ct.c_size_t),('networks',ct.c_size_t),
              ('workspace_size',ct.c_size_t),('kind',ct.c_int),('separations',ct.c_size_t),
              ('multipoles',ct.c_size_t),('s',ct.POINTER(ct.c_double)),
              ('ells',ct.POINTER(ct.c_uint)),('metadata',ct.c_char_p)]


class GradientEmulator:
    """The portable C addon loaded through ctypes; each call has private work."""
    def __init__(self, filename, library):
        self.library_path=str(Path(library).resolve());self.lib=ct.CDLL(self.library_path)
        pointer=ct.POINTER(ct.c_double);size=ct.c_size_t;void=ct.c_void_p;char=ct.c_char_p
        self.lib.fkpt2_emulator_load.argtypes=[char,ct.POINTER(void),char]
        self.lib.fkpt2_emulator_free.argtypes=[void]
        self.lib.fkpt2_emulator_get_info.argtypes=[void];self.lib.fkpt2_emulator_get_info.restype=ct.POINTER(_Info)
        self.lib.fkpt2_emulator_parameter.argtypes=[void,size,pointer,pointer]
        self.lib.fkpt2_emulator_parameter.restype=char
        self.lib.fkpt2_emulator_vjp_workspace_size.argtypes=[void]
        self.lib.fkpt2_emulator_vjp_workspace_size.restype=size
        self.lib.fkpt2_emulator_predict.argtypes=[void,pointer,size,pointer,size,pointer,size,char]
        self.lib.fkpt2_emulator_vjp.argtypes=[void,pointer,size,pointer,size,pointer,size,pointer,size,char]
        self.handle=void();error=ct.create_string_buffer(2048)
        if self.lib.fkpt2_emulator_load(str(Path(filename).resolve()).encode(),ct.byref(self.handle),error):
            raise ValueError(error.value.decode())
        info=self.lib.fkpt2_emulator_get_info(self.handle).contents
        self.parameters,self.outputs,self.workspace=info.parameters,info.outputs,info.workspace_size
        self.gradient_workspace=self.lib.fkpt2_emulator_vjp_workspace_size(self.handle)
        self.metadata=json.loads(info.metadata.decode());self.names=[];bounds=[]
        for i in range(self.parameters):
            low,high=ct.c_double(),ct.c_double()
            self.names.append(self.lib.fkpt2_emulator_parameter(self.handle,i,ct.byref(low),ct.byref(high)).decode())
            bounds.append([low.value,high.value])
        self.bounds=np.asarray(bounds);self.names=tuple(self.names)

    def __del__(self):
        if getattr(self,'handle',None):self.lib.fkpt2_emulator_free(self.handle);self.handle=None

    @staticmethod
    def _pointer(array):return array.ctypes.data_as(ct.POINTER(ct.c_double))

    def predict(self, point):
        point=np.ascontiguousarray(point,dtype=np.float64)
        if point.shape!=(self.parameters,):raise ValueError('Expected one physical parameter vector')
        result=np.empty(self.outputs);work=np.empty(self.workspace);error=ct.create_string_buffer(2048)
        code=self.lib.fkpt2_emulator_predict(self.handle,self._pointer(point),len(point),self._pointer(result),
            len(result),self._pointer(work),len(work),error)
        if code:raise ValueError(error.value.decode())
        return result

    def vjp(self, point, cotangent):
        point=np.ascontiguousarray(point,dtype=np.float64);cotangent=np.ascontiguousarray(cotangent,dtype=np.float64)
        if point.shape!=(self.parameters,) or cotangent.shape!=(self.outputs,):raise ValueError('VJP dimensions differ')
        result=np.empty(self.parameters);work=np.empty(self.gradient_workspace);error=ct.create_string_buffer(2048)
        code=self.lib.fkpt2_emulator_vjp(self.handle,self._pointer(point),len(point),self._pointer(cotangent),
            len(cotangent),self._pointer(result),len(result),self._pointer(work),len(work),error)
        if code:raise ValueError(error.value.decode())
        return result


class BoundedCoordinates:
    """Physical -> log/log1p where requested -> full-prior logit -> whitening.

    All prior support is retained. This changes coordinates, not the model;
    the exact density Jacobian and its derivative accompany every evaluation.
    """
    def __init__(self, names, bounds, transforms=None, mean=None, factor=None):
        self.names=tuple(names);self.bounds=np.asarray(bounds,dtype=float)
        if self.bounds.shape!=(len(names),2) or not np.all(np.isfinite(self.bounds)):
            raise ValueError('Expected finite lower/upper bounds for every parameter')
        self.transforms=transforms or {}
        if any(kind not in ('log','log1p') for kind in self.transforms.values()):raise ValueError('Unknown coordinate transform')
        for name,kind in self.transforms.items():
            if np.any(self.bounds[self.names.index(name)]<=(0 if kind=='log' else -1)):
                raise ValueError('Coordinate transform is undefined at a prior bound')
        # _forward expects the parameter axis last, including batched inputs.
        mapped=self._forward(self.bounds.T)
        self.low,self.high=mapped[0],mapped[1];self.width=self.high-self.low
        self.mean=np.zeros(len(names)) if mean is None else np.asarray(mean,dtype=float)
        self.factor=np.eye(len(names)) if factor is None else np.asarray(factor,dtype=float)
        if (self.mean.shape!=(len(names),) or self.factor.shape!=(len(names),len(names)) or
            not np.all(np.isfinite(self.mean)) or not np.all(np.isfinite(self.factor))):
            raise ValueError('Invalid whitening dimensions or values')
        sign,logdet=np.linalg.slogdet(self.factor)
        if not sign or not np.isfinite(logdet) or np.any(self.width<=0):raise ValueError('Invalid coordinate bounds or whitening')
        self.logdet=float(logdet)

    def _forward(self, point):
        result=np.array(point,dtype=float,copy=True)
        for name,kind in self.transforms.items():
            j=self.names.index(name)
            result[...,j]=np.log(result[...,j]) if kind=='log' else np.log1p(result[...,j])
        return result

    def encode(self, point):
        scaled=(self._forward(point)-self.low)/self.width
        if np.any((scaled<=0)|(scaled>=1)):raise ValueError('Logit coordinates require strict interior prior points')
        q=np.log(scaled)-np.log1p(-scaled)
        return np.linalg.solve(self.factor,(q-self.mean).T).T

    def decode(self, position):return self.decode_with_jacobian(position)[0]

    def decode_with_jacobian(self, position):
        q=self.mean+self.factor@np.asarray(position)
        e=np.exp(-np.abs(q));sig=np.where(q>=0,1/(1+e),e/(1+e))
        mapped=self.low+self.width*sig;physical=mapped.copy()
        derivative=self.width*sig*(1-sig)
        logjac=self.logdet+float(np.sum(np.log(self.width)-np.logaddexp(0,-q)-np.logaddexp(0,q)))
        jacobian_gradient=1-2*sig
        for name,kind in self.transforms.items():
            j=self.names.index(name);physical[j]=np.exp(mapped[j])-(1 if kind=='log1p' else 0)
            scale=np.exp(mapped[j]);logjac+=mapped[j]
            jacobian_gradient[j]+=self.width[j]*sig[j]*(1-sig[j]);derivative[j]*=scale
        return physical,float(logjac),derivative,jacobian_gradient

    @classmethod
    def from_samples(cls,names,bounds,transforms,samples):
        initial=cls(names,bounds,transforms)
        logits=initial.encode(samples)
        return cls(names,bounds,transforms,logits.mean(axis=0),np.linalg.cholesky(np.cov(logits,rowvar=False)))


class EmulatorDensity:
    """Smooth full-prior observed-vector emulator density with analytic gradient."""
    def __init__(self, model, data, covariance, policy, priors, coordinates):
        self.model=model;self.data=np.asarray(data);self.coordinates=coordinates;self.policy=policy
        if (tuple(model.names)!=coordinates.names or
            np.any(model.bounds[:,0]>coordinates.bounds[:,0]) or
            np.any(model.bounds[:,1]<coordinates.bounds[:,1])):
            raise ValueError('Smooth neural proposal must cover the complete coordinate prior in the same parameter order')
        if policy['kind'] not in ('gaussian','hartlap','sellentin_heavens'):
            raise ValueError('Unknown likelihood policy')
        lower=np.linalg.cholesky(covariance);self.whitener=np.linalg.solve(lower,np.eye(len(data)))
        self.priors=priors or {};self.gradient_calls=0
        from fkpt2_survey_data import gaussian_log_prior
        gaussian_log_prior(coordinates.bounds.mean(axis=1),list(model.names),self.priors)

    def physical(self,theta,gradient=False):
        prediction=self.model.predict(theta);difference=self.data-prediction
        residual=self.whitener@difference;chi2=float(residual@residual)
        if self.policy['kind']=='sellentin_heavens':
            mocks=self.policy['mocks'];value=-.5*mocks*np.log1p(chi2/(mocks-1));scale=mocks/(mocks-1+chi2)
        else:
            scale=self.policy['precision_scale'];value=-.5*scale*chi2
        grad=self.model.vjp(theta,scale*(self.whitener.T@residual)) if gradient else None
        for name,spec in self.priors.items():
            j=self.model.names.index(name)
            if spec['kind']=='gaussian':
                value-=.5*((theta[j]-spec['mean'])/spec['sigma'])**2
                if gradient:grad[j]-=(theta[j]-spec['mean'])/spec['sigma']**2
            elif spec['kind']=='log_uniform':
                value-=np.log(theta[j])
                if gradient:grad[j]-=1/theta[j]
            else:raise ValueError('Unsupported additional prior')
        return (float(value),grad) if gradient else float(value)

    def __call__(self,position):
        self.gradient_calls+=1
        theta,jac,derivative,jacgrad=self.coordinates.decode_with_jacobian(position)
        try:value,grad=self.physical(theta,gradient=True)
        except ValueError:return -np.inf,np.zeros_like(position)
        gradient=self.coordinates.factor.T@(derivative*grad+jacgrad)
        return value+jac,gradient


@dataclass
class State:
    position: np.ndarray
    logp: float
    gradient: np.ndarray


def state_at(density,position):
    value,gradient=density(position)
    return State(np.array(position,copy=True),float(value),np.asarray(gradient))


def leapfrog(density,state,momentum,epsilon):
    half=momentum+.5*epsilon*state.gradient
    result=state_at(density,state.position+epsilon*half)
    return result,half+.5*epsilon*result.gradient


def hmc_step(density,state,epsilon,rng,trajectory_length=2.,max_energy_error=1000.):
    momentum=rng.normal(size=len(state.position));initial=state.logp-.5*momentum@momentum
    length=trajectory_length*rng.uniform(.75,1.25);steps=max(1,int(round(length/epsilon)))
    candidate=state;p=momentum;completed=0
    for _ in range(steps):
        candidate,p=leapfrog(density,candidate,p,epsilon)
        completed+=1
        if not np.isfinite(candidate.logp):break
    joint=candidate.logp-.5*p@p;error=initial-joint
    divergent=not np.isfinite(joint) or abs(error)>max_energy_error
    accept=0. if divergent else float(np.exp(min(0.,joint-initial)))
    result=candidate if rng.random()<accept else state
    return result,{'accept_stat':accept,'leapfrogs':completed,'depth':0,'divergent':divergent,
                   'energy_error':float(error),'energy':float(-initial),'max_depth':False}


def nuts_step(density,state,epsilon,rng,max_depth=9,max_energy_error=1000.):
    """Slice-NUTS with recursive tree exclusion and Metropolized doubling.

    A stopped subtree is never promoted at the top level. The within-subtree
    reservoir and top-level Metropolized selection are distinct (Algorithm 6).
    """
    p0=rng.normal(size=len(state.position));joint0=state.logp-.5*p0@p0
    log_slice=joint0-rng.exponential();leaps=0;divergences=0;accept_sum=0.;max_error=0.
    def turning(left,pl,right,pr):
        difference=right.position-left.position
        return difference@pl<0 or difference@pr<0
    def tree(start,p,direction,depth):
        nonlocal leaps,divergences,accept_sum,max_error
        if depth==0:
            new,pnew=leapfrog(density,start,p,direction*epsilon);leaps+=1
            joint=new.logp-.5*pnew@pnew;error=joint0-joint
            # Algorithm 6 tests against the sampled slice, rather than using
            # an absolute energy-error cutoff to prune a different tree.
            continuing=bool(np.isfinite(joint) and joint>log_slice-max_energy_error)
            divergent=not continuing
            divergences+=int(divergent);max_error=max(max_error,abs(error))
            accept_sum+=0. if divergent else np.exp(min(0.,joint-joint0))
            valid=int(np.isfinite(joint) and log_slice<=joint)
            return new,pnew,new,pnew,new,valid,continuing
        left,pl,right,pr,candidate,count,continuing=tree(start,p,direction,depth-1)
        if continuing:
            if direction<0:
                left,pl,_,_,second,n2,s2=tree(left,pl,direction,depth-1)
            else:
                _,_,right,pr,second,n2,s2=tree(right,pr,direction,depth-1)
            if n2 and rng.random()<n2/max(1,count+n2):candidate=second
            count+=n2;continuing=s2 and not turning(left,pl,right,pr)
        return left,pl,right,pr,candidate,count,continuing
    left=right=candidate=state;pl=pr=p0;count=1;continuing=True;depth=0
    while continuing and depth<max_depth:
        direction=-1 if rng.random()<.5 else 1
        if direction<0:left,pl,_,_,proposed,n2,s2=tree(left,pl,direction,depth)
        else:_,_,right,pr,proposed,n2,s2=tree(right,pr,direction,depth)
        if s2 and n2 and rng.random()<min(1.,n2/count):candidate=proposed
        count+=n2;continuing=s2 and not turning(left,pl,right,pr);depth+=1
    return candidate,{'accept_stat':float(accept_sum/max(1,leaps)),'leapfrogs':leaps,'depth':depth,
        'divergent':bool(divergences),'energy_error':float(max_error),'energy':float(-joint0),
        'max_depth':bool(continuing and depth==max_depth)}


def find_step_size(density,state,rng):
    epsilon=.25;p=rng.normal(size=len(state.position));joint0=state.logp-.5*p@p
    def probability(step):
        s,p1=leapfrog(density,state,p,step);joint=s.logp-.5*p1@p1
        return 0. if not np.isfinite(joint) else np.exp(min(0.,joint-joint0))
    accept=probability(epsilon);direction=1 if accept>.5 else -1
    for _ in range(16):
        if (direction==1 and accept<=.5) or (direction==-1 and accept>=.5):break
        epsilon*=2.**direction;accept=probability(epsilon)
    return float(epsilon)


def sample(density,initial,*,draws,warmup,seed,method='nuts',target=None,
           target_accept=.85,trajectory_length=2.,max_depth=9,progress=None):
    """Warm up then freeze dual averaging. Optional reversible-kernel correction.

    target(position) returns the desired log density in the same coordinates.
    If K is reversible for pi_s, its use as a proposal for pi_t accepts with
    min(1, exp[(log pi_t-log pi_s)(y)-(log pi_t-log pi_s)(x)]).
    No direct gradients or differentiation of the hybrid switch are involved.
    """
    if method not in ('hmc','nuts') or draws<1 or warmup<1:raise ValueError('Invalid sampling options')
    rng=np.random.default_rng(seed);state=state_at(density,initial)
    if not np.isfinite(state.logp):raise ValueError('Initial surrogate density is not finite')
    current_target=state.logp if target is None else float(target(state.position))
    if not np.isfinite(current_target):raise ValueError('Initial target density is not finite')
    epsilon=find_step_size(density,state,rng);mu=np.log(10*epsilon);average=np.log(epsilon);hbar=0.
    positions=[];logps=[];records=[]
    for iteration in range(1,warmup+draws+1):
        if method=='hmc':candidate,info=hmc_step(density,state,epsilon,rng,trajectory_length)
        else:candidate,info=nuts_step(density,state,epsilon,rng,max_depth)
        attempted=not np.array_equal(candidate.position,state.position)
        if not attempted:
            candidate_target=current_target;accepted=False;correction=1.
        else:
            candidate_target=candidate.logp if target is None else float(target(candidate.position))
            ratio=(candidate_target-candidate.logp)-(current_target-state.logp)
            correction=0. if not np.isfinite(candidate_target) else float(np.exp(min(0.,ratio)))
            accepted=bool(rng.random()<correction)
        if accepted:state=candidate;current_target=candidate_target
        info.update(outer_accept=accepted,outer_accept_probability=correction,
                    correction_attempted=attempted,
                    step_size=epsilon,warmup=iteration<=warmup)
        positions.append(state.position.copy());logps.append(current_target);records.append(info)
        if iteration<=warmup:
            eta=1/(iteration+10.);hbar=(1-eta)*hbar+eta*(target_accept-info['accept_stat'])
            log_epsilon=mu-np.sqrt(iteration)/.05*hbar
            weight=iteration**(-.75);average=weight*log_epsilon+(1-weight)*average
            epsilon=float(np.exp(np.clip(average if iteration==warmup else log_epsilon,-14.,3.)))
        if progress is not None:progress(iteration,warmup+draws)
    return np.asarray(positions),np.asarray(logps),records

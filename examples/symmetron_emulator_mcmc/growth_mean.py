"""A deterministic growth-response mean for the trained coefficient surfaces.

This is an emulator mean, not a replacement native prediction. The learned
residual and independent original gates determine its final accuracy.
"""
from pathlib import Path
import numpy as np
from scipy.linalg import lstsq
from basis_math import gr_growth_rate,polynomial,powers
from fkpt2_inference import canonical_hash,sha256


def fingerprint():
    return canonical_hash(dict(basis_math=sha256(Path(__file__).with_name('basis_math.py')),
                               growth_mean=sha256(Path(__file__))))


def growth(x,a,k,steps=96):
    """Fixed RK4 input map for D_MG/D_GR and f_MG, with no native calls."""
    omega=(x[:,1]+x[:,2])/x[:,0]**2
    u=np.maximum(np.log(a/x[:,6]),0)[:,None];gain=x[:,4,None]**2*u*u
    q=np.arange(2*steps+1)/(2*steps);v=q**3
    epoch=a*np.exp(u*(v-1));om=omega[:,None]/(omega[:,None]+(1-omega[:,None])*epoch**3)
    symmetry=-np.expm1(-3*u*v)
    onset=np.divide(symmetry,u,out=np.broadcast_to(3*v,epoch.shape).copy(),where=u>0)
    force=3*om[:,:,None]*onset[:,:,None]/(1+(epoch[:,:,None]*x[:,5,None,None]/k[:,None,:])**2*symmetry[:,:,None])
    drag=2*gr_growth_rate(omega[:,None],epoch)+2-1.5*om
    p=np.zeros(k.shape);w=np.zeros(k.shape);dt=1/steps
    def derivative(index,dp,dw):
        factor=3*q[index]**2
        return factor*u*dw,factor*(-u*drag[:,index,None]*dw+force[:,index]*(1+gain*dp))
    for i in range(steps):
        a1,b1=derivative(2*i,p,w)
        a2,b2=derivative(2*i+1,p+dt*a1/2,w+dt*b1/2)
        a3,b3=derivative(2*i+1,p+dt*a2/2,w+dt*b2/2)
        a4,b4=derivative(2*i+2,p+dt*a3,w+dt*b3)
        p+=dt*(a1+2*a2+2*a3+a4)/6;w+=dt*(b1+2*b2+2*b3+b4)/6
    ratio=1+gain*p;rate=gr_growth_rate(omega,a)[:,None]+gain*w/ratio
    return ratio,rate


def scaling(theta,config,k,ells):
    x=np.asarray(theta)[:,:7];a=1/(1+config['solver']['zout']);n=len(x);d=len(k)
    tree=np.ones((n,8,d));loop=np.ones_like(tree)
    active=np.flatnonzero((x[:,4]>0)&(x[:,6]<a))
    if not len(active):return tree,loop
    # The mean uses measured scales for tree terms and mildly larger loop
    # scales. Every approximation here is corrected by the trained residual.
    anchors=np.broadcast_to(np.r_[k,np.sqrt(k*k+.25**2)],(len(active),2*d))
    r,f=growth(x[active],a,anchors);r2=r[:,:d]**2
    om=(x[active,1]+x[active,2])/x[active,0]**2;fg=gr_growth_rate(om,a)[:,None]
    ft=f[:,:d];pole0=np.asarray(ells)==0;pole2=np.asarray(ells)==2
    t=np.repeat(r2[:,None,:],8,axis=1)
    t[:,0,pole0]*=(4+4*ft[:,pole0]/3+ft[:,pole0]**2/5)/(4+4*fg/3+fg**2/5)
    t[:,0,pole2]*=(8*ft[:,pole2]/3+4*ft[:,pole2]**2/7)/(8*fg/3+4*fg**2/7)
    t[:,1,pole0]*=(4+2*ft[:,pole0]/3)/(4+2*fg/3)
    t[:,1,pole2]*=ft[:,pole2]/fg
    l=np.repeat(r[:,None,d:]**4,8,axis=1)
    l[:,:,pole2]*=(f[:,None,d:][:,:,pole2]/fg[:,None,:])**2
    # Pure bias-loop responses have no tree contribution.
    for b in (2,4,5):t[:,b]=l[:,b]
    tree[active]=t;loop[active]=l
    return tree,loop


def fit_weights(baseline,modified,tree,loop,z,indices):
    exponents=powers(4,2);design=polynomial(2*z[:,:4]-1,exponents)
    base=baseline.reshape(len(z),8,-1)
    difference=modified.reshape(base.shape)-base*tree
    multiplier=base*(loop-tree)
    result=np.zeros((len(exponents),8,base.shape[2]))
    for b in range(8):
        for d in range(base.shape[2]):
            matrix=design[indices]*multiplier[indices,b,d,None]
            if np.linalg.norm(matrix)==0:continue
            result[:,b,d]=lstsq(matrix,difference[indices,b,d],cond=1e-6,lapack_driver='gelsd')[0]
    return exponents,result


def offset(baseline,z,tree,loop,exponents,weights):
    blend=np.einsum('np,pbd->nbd',polynomial(2*z[:,:4]-1,exponents),weights)
    return (baseline.reshape(tree.shape)*(tree-1+(loop-tree)*blend)).reshape(len(z),-1)


def predict_offset(arrays,theta,z,config,baseline):
    tree,loop=scaling(theta,config,arrays['mean_k'],arrays['mean_ells'])
    return offset(baseline,z,tree,loop,arrays['mean_powers'],arrays['mean_weights'])

"""Experimental exact-linear RSD/EFT mean; no CLASS or fkPT kernel calls.

Replicates the declared native input resampling, original no-wiggle filter,
fixed variance quadrature, tree resummation, and observation projection.
Not a production emulator; nonlinear loop residuals still require training.
"""
from functools import lru_cache
import numpy as np
from scipy.fft import dst
from scipy.interpolate import CubicSpline,make_interp_spline
from basis_math import gr_growth_rate
from growth_mean import growth
from basis_native import project_basis,BODY_NAMES
from pathlib import Path
from fkpt2_inference import canonical_hash,sha256


def fingerprint():
    root=Path(__file__).parent
    return canonical_hash({name:sha256(root/name) for name in
                           ('basis_math.py','growth_mean.py','loop_math.py','linear_native_mean.py')})


def input_power(arrays,point):
    bounds=arrays['pk_bounds'];tol=8*np.finfo(float).eps
    if np.any(point[:3]<bounds[:,0]-tol) or np.any(point[:3]>bounds[:,1]+tol):
        raise ValueError('Linear input spectrum queried outside the original prior')
    z=np.clip(2*(point[:3]-bounds[:,0])/np.diff(bounds,axis=1)[:,0]-1,-1,1)
    coefficients=arrays['pk_coefficients']
    basis=[np.polynomial.chebyshev.chebvander(t,n-1)[0] for t,n in zip(z,coefficients.shape[:3])]
    logpower=np.einsum('i,j,k,ijkp->p',*basis,coefficients,optimize=True)
    if int(arrays.get('pk_physical',0)):
        logk=np.log(arrays['pk_grid']);query=np.log(arrays['pk_input_grid']*point[0])
        result=make_interp_spline(logk,logpower,k=7)(np.clip(query,logk[0],logk[-1]))
        for mask,xx,yy in [(query<logk[0],logk[:10],logpower[:10]),(query>logk[-1],logk[-10:],logpower[-10:])]:
            slope=np.dot(xx-xx.mean(),yy-yy.mean())/np.sum((xx-xx.mean())**2)
            result[mask]=yy.mean()+slope*(query[mask]-xx.mean())
        logpower=result+3*np.log(point[0]);grid=arrays['pk_input_grid']
    else:grid=arrays['pk_grid']
    return grid,np.exp(logpower)*(point[3]/float(arrays['pk_As_ref']))


def prediction(arrays,theta,config,operator):
    result=[]
    for point in np.atleast_2d(theta):
        k,power=input_power(arrays,point)
        result.append(observed_basis(point,k,power,config,operator))
    return np.array(result)


def mean_terms(arrays,theta,config,operator):
    gr=[];modified=[];a=1/(1+config['solver']['zout'])
    for point in np.atleast_2d(theta):
        k,power=input_power(arrays,point);zero=point.copy();zero[4]=0.
        baseline=observed_basis(zero,k,power,config,operator);gr.append(baseline)
        modified.append(observed_basis(point,k,power,config,operator) if point[4]!=0 and point[6]<a else baseline.copy())
    return np.array(gr),np.array(modified)


def line_fit(x,y):
    sx=np.sum(x);sy=np.sum(y);t=x-sx/len(x)
    b=np.sum(t*y)/np.sum(t*t)
    return (sy-sx*b)/len(x),b


def input_table(k,p,config):
    logk=np.log10(k);logp=np.log10(p)
    step=(logk[-1]-logk[0])/(len(k)-1)
    low=10**(logk[0]-np.trunc(np.log10(k[0]/1e-5)/step)*step)
    high=10**(logk[-1]+np.trunc(np.log10(400/k[-1])/step)*step)
    low=min(low,config['solver']['kmin']);high=max(high,config['solver']['kmax'])
    q=np.log10(low)+np.arange(800)*np.log10(high/low)/799
    result=CubicSpline(logk,logp,bc_type='natural')(np.clip(q,logk[0],logk[-1]))
    for selection,xx,yy in [(q<logk[0],logk[:10],logp[:10]),(q>logk[-1],logk[-10:][::-1],logp[-10:][::-1])]:
        a,b=line_fit(xx,yy);result[selection]=a+b*q[selection]
    return 10**q,10**result


def polint(x,y,query):
    """Vectorized Numerical Recipes five-point interpolation order."""
    q=np.asarray(query);xx=np.broadcast_to(x,(len(q),len(x)))
    c=np.broadcast_to(y,xx.shape).copy();d=c.copy();near=np.argmin(abs(xx-q[:,None]),axis=1)
    result=c[np.arange(len(q)),near].copy();ns=near.copy()
    for m in range(1,len(x)):
        for i in range(len(x)-m):
            ho=x[i]-q;hp=x[i+m]-q;den=(c[:,i+1]-d[:,i])/(ho-hp)
            d[:,i]=hp*den;c[:,i]=ho*den
        pick=2*ns<(len(x)-m)
        result[pick]+=c[np.flatnonzero(pick),ns[pick]]
        result[~pick]+=d[np.flatnonzero(~pick),ns[~pick]-1];ns[~pick]-=1
    return result


def sinft(value):
    return np.r_[0.,dst(np.asarray(value)[1:],type=1)/2]


def no_wiggle(k,p,h):
    n=65536;grid=np.linspace(7e-5/h,7/h,n)
    spline=CubicSpline(k,p,bc_type='natural')
    transformed=sinft(np.log10(grid*spline(grid)));prepared=transformed.copy()
    cut=np.arange(121,240)
    # The native filter uses these same five neighbours throughout the gap,
    # including its original one-index offset in the even branch.
    even=np.array([117,118,242,243,244]);odd=np.array([118,119,241,242,243])
    prepared[2*cut-1]=polint(even,transformed[2*even-1],cut+1)
    prepared[2*cut-2]=polint(odd,transformed[2*odd-2],cut)
    filtered=10**(sinft(prepared)*(2/n))/grid
    result=CubicSpline(grid,filtered,bc_type='natural')(k)
    low=k<=.001;high=k>=grid[-1]
    anchor=grid[7];correction=(spline(anchor)-filtered[7])/filtered[7]
    result[low]=p[low]/(1+k[low]/anchor*correction)
    result[high]=p[high]
    return result


@lru_cache(maxsize=8)
def gauss(n):return np.polynomial.legendre.leggauss(n)


def sigma_ir(k,nw,n):
    x,w=gauss(n);lo=np.log10(k[0]);hi=np.log10(.4)
    y=(lo+hi)/2+(hi-lo)/2*x;q=10**y;z=q*104;z2=z*z
    j0=np.sin(z)/z;j2=(3/z2-1)*np.sin(z)/z-3*np.cos(z)/z2
    small=z<.8;j0[small]=1-z2[small]/6+z2[small]**2/120
    j2[small]=z2[small]/15-z2[small]**2/210
    weight=(hi-lo)/2*w*q*CubicSpline(k,nw,bc_type='natural')(q)*np.log(10)/(6*np.pi**2)
    return np.sum(weight*(1-j0+2*j2)),np.sum(weight*3*j2)


def fields(point,k,p,config,steps=384):
    internal,linear=input_table(k,p,config)
    omega=(point[1]+point[2])/point[0]**2;a=1/(1+config['solver']['zout'])
    fg=gr_growth_rate(omega,a)
    if point[4]!=0 and point[6]<a:
        ratio,f=growth(np.asarray(point)[None,:7],a,internal[None,:],steps)
        linear*=ratio[0]**2;f=f[0]
    else:f=np.full(len(internal),fg)
    nw=no_wiggle(internal,linear,point[0]);sigma,delta=sigma_ir(internal,nw,config['solver']['variance_points'])
    return internal,linear,nw,f,fg,sigma,delta


def spectral_basis(point,k,p,config,steps=384):
    internal,linear,nw,f,f0,sigma,delta=fields(point,k,p,config,steps)
    settings=config['solver'];theory=10**(np.log10(settings['kmin'])+np.arange(settings['Nk'])*np.log10(settings['kmax']/settings['kmin'])/(settings['Nk']-1))
    pl=CubicSpline(internal,linear,bc_type='natural')(theory)
    pn=CubicSpline(internal,nw,bc_type='natural')(theory)
    rate=CubicSpline(internal,f,bc_type='natural')(theory)
    mu,w=gauss(16);mu2=mu**2;k2=theory[:,None]**2
    variance=(1+f0*mu2*(2+f0))*sigma+f0*f0*mu2*(mu2-1)*delta
    damp=np.exp(-k2*variance)
    tree=pn[:,None]+damp*(pl-pn)[:,None]*(1+k2*variance)
    eft=pn[:,None]+damp*(pl-pn)[:,None]
    angular=np.zeros((8,len(theory),len(mu)))
    angular[0]=(2+rate[:,None]*mu2)**2*tree
    angular[1]=(4+2*rate[:,None]*mu2)*tree
    angular[3]=tree;angular[6]=100*k2*eft;angular[7]=150*k2*mu2*eft
    project=np.array([w/2,5*w*(3*mu2-1)/4,9*w*(35*mu2**2-30*mu2+3)/16])
    return theory,np.einsum('lm,bkm->blk',project,angular)


def observed_basis(point,k,p,config,operator,steps=384):
    theory,coefficient=spectral_basis(point,k,p,config,steps)
    cosmology=dict(config['class'])
    for name,value in zip(BODY_NAMES[:4],point[:4]):cosmology[config['parameters'][name]['target'][6:]]=float(value)
    return project_basis(operator,theory,coefficient,cosmology)

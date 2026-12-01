"""Original RSD/IR algebra applied to emulated loop tables; no native solve."""
from functools import lru_cache
from pathlib import Path
import sys
import numpy as np
from scipy.integrate import solve_ivp
from scipy.interpolate import CubicSpline

from linear_native_mean import sigma_ir,gauss


def velocity_variance(linear,f0,points=512):
    """Original fast model's full-spectrum variance for both loop tables."""
    nodes,weights=gauss(points)
    low=np.log10(linear[0,0]);high=np.log10(linear[-1,0])
    logk=(low+high)/2+(high-low)/2*nodes;k=10**logk
    power=CubicSpline(linear[:,0],linear[:,1],bc_type='natural')(k)
    rate=CubicSpline(linear[:,0],linear[:,2],bc_type='natural')(k)/f0
    return np.log(10)/(6*np.pi**2)*(high-low)/2*np.sum(weights*k*power*rate*rate)


def variance_shift(table,variance,sign):
    """Remove (+) or restore (-) the three known velocity counterterms."""
    result=table.copy()
    base=table[:,0]**2*variance*table[:,27]
    ratio=table[:,28]/table[:,29]
    result[:,12]+=sign*base
    result[:,14]+=sign*2*base*ratio
    result[:,17]+=sign*base*ratio*ratio
    return result


def background_coefficients(omega,z,tauini=-4.):
    """Fast model's LCDM large-scale coefficients with original finite ICs.

    Reduction of fkpt2_diffeqs.c/model_lcdm.c at k=p and x=1e-7.
    S3II/S3FL/S3dI vanish for LCDM. The angular factor cancels in
    the remaining S3I equation; retain the native third-order initial value.
    """
    end=-np.log1p(z)
    e=np.exp(tauini)
    initial=[e,e,3*e*e/7,6*e*e/7,5*e**3/63,15*e**3/63]
    def derivative(t,y):
        om=omega/(omega+(1-omega)*np.exp(3*t))
        f1=1.5*om;drag=2-f1
        d,dp,d2,d2p,d3,d3p=y
        return [dp,f1*d-drag*dp,d2p,f1*d2-drag*d2p+f1*d*d,
                d3p,f1*d3-drag*d3p+f1*(d2*d+d**3)]
    y=solve_ivp(derivative,(tauini,end),initial,method='DOP853',rtol=2e-13,atol=2e-16).y[:,-1]
    d,dp,d2,d2p,d3,d3p=y
    f=dp/d
    a=d2/((3/7)*d*d)
    ap=d2p/((3/7)*d*d)-2*a*f
    return np.array([f,a,ap/f,(21/5)*d3/d**3,(21/5)*d3p/d**3/(3*f)])


def angular_loop(table,mu,b1,b2,alpha0=0.,alpha2=0.):
    column=lambda j:table[:,j,None]
    k=column(0);pl=column(27);fk=column(28);f=column(29)
    u=mu[None,:]**2
    bs2=-4*(b1-1)/7;b3=32*(b1-1)/315
    dd=b1*b1*(column(1)+column(4))+2*b1*b2*column(19)+2*b1*bs2*column(20)
    dd+=b2*b2*column(21)+bs2*bs2*column(23)+2*b2*bs2*column(22)+2*b1*b3*column(26)
    du=b1*(column(2)+column(5))+b2*column(24)+bs2*column(25)+b3*fk/f*column(26)
    uu=column(3)+column(6)
    # Preserve the original b1^3 A(f0/b1) and b1^4 D(f0/b1) form.
    q=f/b1
    a=q*column(7)*u+q*q*(column(8)*u+column(9)*u*u)
    a+=q**3*(column(10)*u*u+column(11)*u**3)
    d=q*q*(column(12)*u+column(13)*u*u)
    d+=q**3*(column(14)*u*u+column(15)*u**3)
    d+=q**4*(column(16)*u*u+column(17)*u**3+column(18)*u**4)
    return dd+2*u*f*du+u*u*f*f*uu+b1**3*a+b1**4*d+(alpha0+alpha2*u)*k*k*pl


def spectral_basis(linear,loops,variance_points=512):
    """Reconstruct exactly the eight nuisance responses from original tables."""
    wiggle,nw=loops
    k=wiggle[:,0,None];pl=wiggle[:,27,None];pn=nw[:,27,None]
    rate=wiggle[:,28,None];f0=wiggle[0,29]
    sigma,delta=sigma_ir(linear[:,0],linear[:,4],variance_points)
    mu,w=gauss(16);u=mu[None,:]**2
    variance=(1+f0*u*(2+f0))*sigma+f0*f0*u*(u-1)*delta
    damping=np.exp(-k*k*variance)
    tree=pn+damping*(pl-pn)*(1+k*k*variance)
    project=np.array([w/2,5*w*(3*mu**2-1)/4,9*w*(35*mu**4-30*mu**2+3)/16])
    points=[(2,0,0,0),(1,0,0,0),(3,0,0,0),(2,1,0,0),(2,-1,0,0),(3,1,0,0),(2,0,100,0),(2,0,0,150)]
    values=[]
    for b1,b2,a0,a2 in points:
        angular=(b1+rate*u)**2*tree
        angular+=damping*angular_loop(wiggle,mu,b1,b2,a0,a2)+(1-damping)*angular_loop(nw,mu,b1,b2,a0,a2)
        values.append(np.einsum('lm,km->lk',project,angular))
    v=np.array(values)
    return np.stack([v[0],(v[2]-v[1])/2,(v[3]-v[4])/2,(v[2]+v[1]-2*v[0])/2,
                     v[5]-v[2]-v[3]+v[0],(v[3]+v[4]-2*v[0])/2,v[6]-v[0],v[7]-v[0]])


if __name__=='__main__':
    import json
    directory=R/'loop-operator-native-v1'
    ledger=json.loads((directory/'generation.json').read_text())
    errors=[];growth=[]
    for entry in ledger['chunks'][:2]:
        with np.load(directory/entry['name'],allow_pickle=False) as b:
            for i in range(len(b['X'])):
                survey=ledger['metadata']['surveys'][int(b['survey_index'][i])]
                config=json.loads((R/f'constant-quadrature-inputs/configs/{survey}_fast.json').read_text())
                point=b['X'][i];omega=(point[1]+point[2])/point[0]**2
                bg=background_coefficients(omega,config['solver']['zout'],config['solver']['tauini'])
                growth.append(abs(bg[0]-b['summary'][i,0,0]))
                for phase in range(2):
                    expected=b['rsd_basis'][i,phase]
                    actual=spectral_basis(b['linear'][i,phase],b['loops'][i,phase],config['solver']['variance_points'])
                    error=np.max(abs(actual-expected))
                    errors.append(error)
    print(json.dumps(dict(native_points=len(growth),maximum_spectral_absolute_difference=max(errors),
                         maximum_gr_growth_difference=max(growth))))

#!/usr/bin/env python3
"""Full Symmetron: independent scalar expansion, SPT recursion and interfaces."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import math
from pathlib import Path
import tempfile
import time

import numpy as np
from scipy.integrate import solve_ivp

from test_fkpt_regression import LCDM_SPECTRUM, PROJECT, run
from test_symmetron import TABLES, model_options, reference_growth


def reference_kernels(configs, *, beta0=1., m0=1., a_ssb=.5, Om=.3,
                      zout=.5, screening=1., step=.03):
    """Generic subset SPT recursion, integrated from EdS ICs with DOP853.

    Three independent linear modes, all three pairs and the symmetrized
    triple are evolved, rather than the C solver's collapsed ten-state
    system and precomputed GR coefficients. Velocity is -div(v)/(aH).
    """
    k, p, x = np.array(configs).T
    v = np.zeros((3, len(k), 3))
    v[0, :, 2] = k
    v[1, :, 0] = p*np.sqrt(1-x*x)
    v[1, :, 2] = p*x
    v[2] = -v[1]
    ks = np.sum(v*v, axis=2)
    pairs = [(1, 2), (0, 2), (0, 1)]
    pv = np.array([v[j]+v[l] for j, l in pairs])
    ps = np.sum(pv*pv, axis=2)

    def ab(u, w):
        u2, w2 = np.sum(u*u, axis=1), np.sum(w*w, axis=1)
        dot = np.sum(u*w, axis=1)
        valid = (u2*w2 != 0)
        alpha = np.divide(dot, u2, out=np.zeros_like(dot), where=valid)+valid
        beta = np.divide(np.sum((u+w)**2, axis=1)*dot, 2*u2*w2,
                         out=np.zeros_like(dot), where=valid)
        return alpha, beta

    aa, ar, bb, oa, ob, orr = [], [], [], [], [], []
    for i, (j, l) in enumerate(pairs):
        a, b = ab(v[j], v[l]); a_rev, _ = ab(v[l], v[j])
        out, bout = ab(v[i], pv[i]); outrev, _ = ab(pv[i], v[i])
        aa.append(a); ar.append(a_rev); bb.append(b)
        oa.append(out); ob.append(bout); orr.append(outrev)
    aa, ar, bb, oa, ob, orr = map(np.array, (aa, ar, bb, oa, ob, orr))
    a = math.exp(-4)
    y = np.zeros((16, len(k)))
    y[:8] = a
    for i in range(3):
        y[8+2*i] = a*a*(5*(aa[i]+ar[i])/14+2*bb[i]/7)
        y[9+2*i] = a*a*(3*(aa[i]+ar[i])/14+4*bb[i]/7)
    c = sum(oa[i]*y[8+2*i]/a**2+orr[i]*y[9+2*i]/a**2 for i in range(3))/3
    d = sum(2*ob[i]*y[9+2*i]/a**2 for i in range(3))/3
    y[14] = a**3*(7*c+2*d)/18
    y[15] = a**3*(c+2*d)/6
    transition = math.log(a_ssb)

    def rhs(eta, y, broken):
        if broken and eta == transition:
            eta = np.nextafter(eta, math.inf)
        a = math.exp(eta)
        omega = Om/(Om+(1-Om)*a**3)
        B, F = 1.5*omega, 2-1.5*omega
        s = -math.expm1(3*(transition-eta)) if broken else 0.
        mu = 1+2*beta0**2*s*ks/(ks+a*a*m0*m0*s) if broken else np.ones_like(ks)
        mup = np.ones_like(ps)
        if broken:
            mup += np.divide(2*beta0**2*s*ps, ps+a*a*m0*m0*s,
                             out=np.zeros_like(ps), where=ps != 0)
        gpair, gouter = np.zeros_like(ps), np.zeros_like(ps)
        g3 = np.zeros_like(k)
        if broken and beta0 and screening:
            # Solve the KG hierarchy in physical inverse-length units.
            T = m0*m0*(a_ssb/a)**3/2
            mass2 = m0*m0*s
            P = ks/a**2+mass2
            Pp = ps/a**2+mass2
            r = T/P
            W = np.array([screening*s*(T*(r[j]+r[l])/2
                         -1.5*mass2*r[j]*r[l])/Pp[i]
                          for i, (j, l) in enumerate(pairs)])
            E2 = Om/a**3+1-Om
            C_over_H2 = 6*Om*beta0**2/(a_ssb**3*m0*m0*E2)
            gpair = -C_over_H2*ps/a**2*W
            for i in range(3):
                rp = T/Pp[i]
                wout = screening*s*(T*(r[i]+rp)/2-1.5*mass2*r[i]*rp)/(k*k/a**2+mass2)
                gouter[i] = -C_over_H2*k*k/a**2*wout
            chi_u3 = -screening*(T*np.mean(W, axis=0)
                       -3*mass2*np.mean(r*W, axis=0)
                       -.5*m0*m0*s*s*np.prod(r, axis=0))/(k*k/a**2+mass2)
            g3 = -C_over_H2*k*k/a**2*chi_u3
        dy = np.zeros_like(y)
        for i in range(4):
            dy[2*i] = y[2*i+1]
            dy[2*i+1] = B*(mu[i] if i<3 else 1)*y[2*i]-F*y[2*i+1]
        for i, (j, l) in enumerate(pairs):
            n = 8+2*i
            dy[n] = y[n+1]+(aa[i]*y[2*j+1]*y[2*l]+ar[i]*y[2*l+1]*y[2*j])/2
            dy[n+1] = B*mup[i]*y[n]-F*y[n+1]+bb[i]*y[2*j+1]*y[2*l+1]+gpair[i]*y[2*j]*y[2*l]
        dy[14] = y[15]
        dy[15] = B*mu[0]*y[14]-F*y[15]+g3*y[0]*y[2]*y[4]
        for i in range(3):
            n = 8+2*i
            dy[14] += (oa[i]*y[2*i+1]*y[n]+orr[i]*y[n+1]*y[2*i])/3
            dy[15] += 2*(ob[i]*y[2*i+1]*y[n+1]+gouter[i]*y[2*i]*y[n])/3
        return dy

    end = -math.log1p(zout)
    boundaries = sorted({-4., end, *([transition] if -4 < transition < end else [])})
    for start, stop in zip(boundaries, boundaries[1:]):
        broken = start >= transition and beta0 != 0
        shape=y.shape
        solution=solve_ivp(lambda t,z:rhs(t,z.reshape(shape),broken).ravel(),
            (start,stop),y.ravel(),method='DOP853',rtol=2e-11,atol=1e-14,
            first_step=min(1e-6,stop-start) if broken else None,max_step=step)
        assert solution.success,solution.message
        y=solution.y[:,-1].reshape(shape)
    f0=y[7]/y[6]
    return np.array([y[12]/(y[0]*y[2]),y[13]/(f0*y[0]*y[2]),
        y[14]/(y[0]*y[2]*y[4]),y[15]/(f0*y[0]*y[2]*y[4]),
        y[10]/(y[0]*y[4]),y[11]/(f0*y[0]*y[4])]).T


def scalar_expansion(eta, vectors, *, beta0=1., m0=1., a_ssb=.5, Om=.3, screening=1.):
    """Independent polynomial KG solve with distinct formal Fourier modes.

    Each bitmask labels a square-free monomial in three amplitudes.
    Ordered polynomial multiplication supplies combinatorial factors;
    dividing by n! returns the symmetrized SPT vertex.
    """
    s = -math.expm1(3*(math.log(a_ssb)-eta))
    if s <= 0 or beta0 == 0 or screening == 0: return np.zeros(2)
    a=math.exp(eta); chi=math.sqrt(s); v=m0*m0/2; T=v*(a_ssb/a)**3
    u={}
    def product(*polys):
        out={0:1.}
        for poly in polys:
            nxt={}
            for mask, val in out.items():
                for other, value in poly.items():
                    if mask & other == 0:
                        key=mask|other; nxt[key]=nxt.get(key,0)+val*value
            out=nxt
        return out
    density={1:1.,2:1.,4:1.}
    source={}
    for degree in (1,2,3):
        du=product(density,u); uu=product(u,u); uuu=product(u,u,u)
        for mask in range(1,8):
            if mask.bit_count() != degree: continue
            momentum=sum((vectors[i] for i in range(3) if mask & (1<<i)),np.zeros(3))
            q2=np.dot(momentum,momentum)/a**2
            nonlinear=screening*(T*du.get(mask,0)+3*v*chi*uu.get(mask,0)+v*uuu.get(mask,0))
            u[mask]=-(T*chi*density.get(mask,0)+nonlinear)/(q2+m0*m0*s)
            source[mask]=-q2*chi*u[mask]*6*Om*beta0**2/(a_ssb**3*m0*m0*(Om/a**3+1-Om))
    return np.array([source[3]/2,source[7]/6])


def check_probe(probe, scratch):
    cases=[{}, dict(beta0=0), dict(beta0=0,Om=1.), dict(m0=.2,beta0=.6,a_ssb=.4), dict(zout=1.),
           dict(zout=1.5),dict(screening=0),dict(screening=.4),
           dict(Om=.4088097112272685,beta0=.9233655859292106,
                m0=.8302082188657572,a_ssb=.35816061442645186)]
    for case in cases:
        params={k:v for k,v in case.items() if k in ('beta0','m0','a_ssb')}
        top={k:v for k,v in case.items() if k not in params}
        refs=None
        for method in ('rkqs','bsstep'):
            output=run([probe,'eps=1e-10',f'integration_method={method}',
                        f'modelOptions={model_options(**params)}',
                        *(f'{k}={v}' for k,v in {'Om':.3,**top}.items())],scratch)
            second=[]; third=[]
            for line in output.splitlines():
                kind,*raw=line.split(); values=np.array(list(map(float,raw)))
                assert np.isfinite(values).all()
                if kind=='second':
                    np.testing.assert_allclose(values[3:5],values[5:7],rtol=2e-10,atol=1e-11)
                    if values[2]==-1:
                        np.testing.assert_array_equal(values[3:5],0)
                    else: second.append(values[:5])
                elif kind=='third':
                    np.testing.assert_allclose(values[3:5],values[7:9],rtol=2e-8,atol=1e-12)
                    third.append(values[:7])
                elif kind=='roundoff':
                    # UV F3 is of order 1e-12 here and can cross zero. Retain
                    # the usual relative bound on F2 and an absolute bound on
                    # the cancellation-limited F3, with independent DOP853.
                    uvref=reference_kernels([values[:3]],**case,step=.015)[0]
                    np.testing.assert_allclose(values[3:7],uvref[:4],rtol=3e-6,atol=3e-10)
                    np.testing.assert_allclose(values[5:7],values[7:9],rtol=2e-8,atol=3e-10)
                else:
                    eta,j=values[:2]; j=int(j)
                    vectors=.1*np.array([[1,0,0],[0,2,0],[-1,1,1] if j==0 else [0,-2,0]])
                    expected=scalar_expansion(eta,vectors,**case) if 'zout' not in case else scalar_expansion(eta,vectors,**params)
                    np.testing.assert_allclose(values[2:],expected,rtol=3e-9,atol=1e-12)
            second=np.array(second); third=np.array(third)
            if refs is None:
                refs=reference_kernels(second[:,:3],**case)
                fine=reference_kernels(second[:,:3],**case,step=.015)
                np.testing.assert_allclose(refs,fine,rtol=2e-7,atol=2e-11)
                refs=fine
            actual=np.column_stack((second[:,3:5],third[:,3:7]))
            np.testing.assert_allclose(actual,refs,rtol=3e-6,atol=3e-10)
            if case.get('Om')==1.:
                k,p,x=second[:,:3].T; r=p/k; gamma=1-x*x
                def eds(sign):
                    xx=sign*x; denom=1+r*r-2*r*xx
                    f=5*gamma**2/(63*denom)-xx**2/(6*r*r)+gamma*xx*(1-r*xx)/(7*r*denom)
                    g=-4*gamma**2/(21*denom)-xx**2/(6*r*r)+gamma*(1-r*xx)/(7*denom)+2*gamma*xx/(7*r)
                    return np.array([f,g]).T
                np.testing.assert_allclose(actual[:,2:4],(eds(1)+eds(-1))/2,rtol=1e-7,atol=1e-12)
    print('SymmetronFull: scalar polynomial expansion, generic SPT recursion, both ODE methods and limits passed',flush=True)


def cli(executable,scratch,name,**options):
    settings=dict(model='SymmetronFull',Nk=4,nquadSteps=36,kmax=.2,Om=.3,eps=1e-9,verbose=0)
    root=scratch/name
    start=time.monotonic()
    run([executable,f'fnamePS={LCDM_SPECTRUM}',f'rootDir={root}',
         *(f'{k}={v}' for k,v in {**settings,**options}.items())],scratch)
    result={name:np.loadtxt(root/f'{name}.txt') for name in TABLES}
    assert all(np.isfinite(table).all() for table in result.values())
    return result,time.monotonic()-start


def check_cli(executable,scratch):
    full,duration=cli(executable,scratch,'full')
    threaded,_=cli(executable,scratch,'threaded',numberThreads=4)
    for table in TABLES: np.testing.assert_array_equal(threaded[table],full[table])
    fast,_=cli(executable,scratch,'fast',model='Symmetron')
    np.testing.assert_array_equal(full['linear'],fast['linear'])
    # All second/third-order matter/velocity terms must actually use full kernels.
    for table in ('kfunctions','kfunctions_nw'):
        for col in (*range(1,12),19,20,24,25):
            assert not np.array_equal(full[table][:,col],fast[table][:,col]),(table,col)
    for model_opts in ('beta0=-1','beta0=1'):
        result,_=cli(executable,scratch,'sign-'+model_opts,modelOptions=model_opts)
        for table in TABLES: np.testing.assert_array_equal(result[table],full[table])
    for z in (.5,1.,1.5):
        gr,_=cli(executable,scratch,f'gr-{z}',model='LCDM',zout=z)
        opts={'modelOptions':'beta0=0'} if z==.5 else {}
        limit,_=cli(executable,scratch,f'limit-{z}',zout=z,**opts)
        np.testing.assert_allclose(limit['linear'],gr['linear'],rtol=2e-8,atol=1e-8)
        # The legacy third-order displacement IC has a decaying transient,
        # even in EdS. Full kernels use growing EdS SPT ICs, checked above.
        for table in ('kfunctions','kfunctions_nw'):
            scale=gr[table][:,27:28]
            err=np.abs(limit[table][:,1:26]-gr[table][:,1:26])/scale
            np.testing.assert_array_less(err[:,[i-1 for i in range(1,26) if i not in (4,5,6)]],2e-7)
            assert np.max(err)<5e-4, np.max(err)
        np.testing.assert_allclose(limit['rsd_multipoles'],gr['rsd_multipoles'],rtol=4e-4,atol=1e-5)
    no_screen,_=cli(executable,scratch,'no-screen',screening=0)
    np.testing.assert_array_equal(no_screen['linear'],full['linear'])
    assert not np.array_equal(no_screen['rsd_multipoles'],full['rsd_multipoles'])
    direct,_=cli(executable,scratch,'direct',is_PS_input_LCDM=0)
    lcdm,_=cli(executable,scratch,'normalization-lcdm',model='LCDM')
    np.testing.assert_array_equal(direct['linear'][:,1],lcdm['linear'][:,1])
    np.testing.assert_array_equal(direct['linear'][:,2:4],full['linear'][:,2:4])
    long_range,_=cli(executable,scratch,'long-range',modelOptions='m0=.001')
    k,power,f,growth,_=long_range['linear'].T
    dref,fref=reference_growth(k,m0=.001)
    dzero,_=reference_growth(np.array([0.]))
    np.testing.assert_allclose(f,fref,rtol=3e-7)
    np.testing.assert_allclose(power/lcdm['linear'][:,1],(growth/dzero[0])**2,rtol=3e-7)
    # Full run parameters, including private options, survive a saved rerun.
    used=next((scratch/'full'/'tmp').glob('*-usedvalues'))
    rerun=scratch/'rerun'
    run([executable,used,f'rootDir={rerun}'],scratch)
    for table in TABLES:
        np.testing.assert_array_equal(np.loadtxt(rerun/f'{table}.txt'),full[table])
    tighter,_=cli(executable,scratch,'bsstep',integration_method='bsstep',eps=1e-10)
    for table in TABLES:
        if table.startswith('kfunctions'):
            # A and P13 integrals contain large cancellations at soft k.
            # Bound their absolute error relative to the linear spectrum.
            error=np.abs(tighter[table][:,1:27]-full[table][:,1:27])
            np.testing.assert_array_less(error,np.broadcast_to(1e-8*full[table][:,27:28]+1e-8,error.shape))
            np.testing.assert_allclose(tighter[table][:,27:],full[table][:,27:],rtol=2e-7)
        else:
            np.testing.assert_allclose(tighter[table],full[table],rtol=2e-5,atol=1e-7)
    for eps in (1e-4,1e-7):
        loose,_=cli(executable,scratch,f'tolerance-{eps}',eps=eps)
        for table in TABLES:
            if table.startswith('kfunctions'):
                error=np.abs(loose[table][:,1:27]-full[table][:,1:27])
                bound=100*eps*full[table][:,27:28]+1e-8
                np.testing.assert_array_less(error,np.broadcast_to(bound,error.shape))
            else:
                np.testing.assert_allclose(loose[table],full[table],rtol=100*eps,atol=1e-7)
    sampled=[cli(executable,scratch,f'quadrature-{n}',nquadSteps=n)[0]['rsd_multipoles'][:,1:]
             for n in (180,360,720)]
    errors=[np.max(np.abs((a-sampled[-1])/sampled[-1])) for a in sampled[:-1]]
    assert errors[1]<.002 and errors[1]<errors[0]/3,errors
    for options,message in [({'modelOptions':'m0=0'},'m0 > 0'),
        ({'modelOptions':'m0=1e-155'},'representable'),
        ({'modelOptions':'m0=1e155'},'m0 > 0'),
        ({'modelOptions':'a_ssb=0'},'a_ssb'),({'modelOptions':'beta0=1e200'},'beta0'),
        ({'modelOptions':'a_ssb=.01'},'tauini'),({'screening':-1},'screening'),
        ({'clpt':'true'},'CLPT/GSM'),({'gsm':'true'},'CLPT/GSM')]:
        run([executable,'model=SymmetronFull',f'fnamePS={LCDM_SPECTRUM}',
            *(f'{k}={v}' for k,v in options.items())],scratch,expected_error=message)
    print(f'SymmetronFull: full loop routing, GR limits, nonlinear-source control and CLI checks passed ({duration:.2f}s small run)',flush=True)
    return full


def check_python(executable,scratch):
    import fkpt2
    assert 'SymmetronFull' in fkpt2.available_models()
    native,_=cli(executable,scratch,'native-python')
    solver=fkpt2.FKPT2(model='SymmetronFull',Nk=4,nquad=36,kmax=.2,Om=.3,eps=1e-9,verbose=0)
    k,pk=np.loadtxt(LCDM_SPECTRUM).T
    one=solver.compute(k,pk)
    four=solver.compute(k,pk,numberThreads=4)
    for name in TABLES:
        field='multipoles' if name=='rsd_multipoles' else name
        np.testing.assert_allclose(getattr(one,field),native[name],rtol=1e-6,atol=1e-9)
        np.testing.assert_array_equal(getattr(one,field),getattr(four,field))
    def compute(beta): return solver.compute(k,pk,modelOptions=model_options(beta0=beta)).multipoles
    serial=list(map(compute,(0.,.6,1.)))
    with ThreadPoolExecutor(max_workers=3) as pool: concurrent=list(pool.map(compute,(0.,.6,1.)))
    for a,b in zip(serial,concurrent): np.testing.assert_array_equal(a,b)
    try: solver.compute(k,pk,modelOptions='m0=-1')
    except ValueError as e: assert 'm0 > 0' in str(e)
    else: raise AssertionError('invalid parameters accepted')
    np.testing.assert_array_equal(solver.compute(k,pk).multipoles,one.multipoles)
    print('SymmetronFull: CLI/Python agreement, concurrent calls, thread counts and recovery passed',flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--fkpt2',type=Path,default=PROJECT/'fkpt2')
    parser.add_argument('--probe',type=Path)
    parser.add_argument('--python',action='store_true')
    args=parser.parse_args()
    with tempfile.TemporaryDirectory(prefix='fkpt2-symmetron-full-') as tmp:
        scratch=Path(tmp)
        if args.probe: check_probe(args.probe.resolve(),scratch)
        check_cli(args.fkpt2.resolve(),scratch)
        if args.python: check_python(args.fkpt2.resolve(),scratch)

if __name__=='__main__': main()

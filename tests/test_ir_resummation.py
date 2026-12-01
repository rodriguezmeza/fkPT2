#!/usr/bin/env python3
"""Independent perturbative-order checks of the paper-comparison IR assembly.

For P_L -> lambda P_L, the standard resummation must recover the unresummed
SPT spectrum through lambda^2. Dropping the Kaiser compensation fails this
test at lambda^2 even if it happens to improve a digitized-curve fit.
"""
import sys
from pathlib import Path
from types import SimpleNamespace
import unittest

import numpy as np
from scipy.special import eval_legendre

PROJECT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(PROJECT/"python"), str(PROJECT/"examples")]
import reproduce_symmetron_paper as paper


def fixture(amplitude=1., wiggles=True):
    k = np.array([.06, .10, .14]); pk = amplitude*np.array([500., 400., 300.])
    fk = np.array([.75, .80, .85]); f0 = .7
    cols = paper.fkpt2.column_names("kfunctions")
    arrays = []
    for nw in (False, True):
        a = np.zeros((3, len(cols)))
        values = dict(k=k, pklinear=pk*(.95 if nw and wiggles else 1), fk=fk,
            P22dd=amplitude**2*np.array([120.,80.,50.])*(.9 if nw and wiggles else 1),
            P22du=amplitude**2*np.array([90.,60.,40.])*(.9 if nw and wiggles else 1),
            P22uu=amplitude**2*np.array([70.,50.,30.])*(.9 if nw and wiggles else 1))
        for name, v in values.items(): a[:, cols.index(name)] = v
        arrays.append(a)
    result = SimpleNamespace(kfunctions=arrays[0],kfunctions_nw=arrays[1],f0=f0)
    pars = dict(b1=1.6,b2=0.,bs2=0.,b3nl=0.,alpha0=0.,alpha2=0.,alpha4=0.,ctilde=0.,pshotp=0.)
    const = dict(sigma2v=amplitude*20.,Sigma2=amplitude*30.,deltaSigma2=amplitude*4.)
    return result, pars, const, k, pk, fk


class IRTests(unittest.TestCase):
    def test_one_loop_spt_limit(self):
        errors = {x:[] for x in ("kaiser","printed_eq444","none")}
        mu,w = np.polynomial.legendre.leggauss(16); u=mu[None,:]**2
        for amplitude in (.02,.01,.005):
            r,b,s,k,pl,f = fixture(amplitude)
            sp = (b['b1']+u*f[:,None])**2*pl[:,None]
            sp += amplitude**2*(b['b1']**2*np.array([120.,80.,50.])[:,None]
                +2*u*r.f0*b['b1']*np.array([90.,60.,40.])[:,None]
                +u*u*r.f0**2*np.array([70.,50.,30.])[:,None])
            for mode in errors:
                ir = paper.reconstruct(r,b,rate="fk",constants=s,angular_mu=mu,ir_compensation=mode)[0][:,1:]
                errors[mode].append(float(np.max(abs(ir-sp))))
        # Halving lambda reduces the leading standard error by eight, and
        # the nonstandard controls' leading error by four.
        np.testing.assert_allclose(np.array(errors['kaiser'][:-1])/errors['kaiser'][1:],8.,rtol=.015)
        for mode in ('printed_eq444','none'):
            np.testing.assert_allclose(np.array(errors[mode][:-1])/errors[mode][1:],4.,rtol=.015)

    def test_compensation_difference_and_projection(self):
        r,b,s,k,pl,f=fixture();mu,w=np.polynomial.legendre.leggauss(16);u=mu[None,:]**2
        S=(1+u*f[:,None]*(2+f[:,None]))*s['Sigma2']+u*f[:,None]**2*(u-1)*s['deltaSigma2']
        C=np.exp(-k[:,None]**2*S)*k[:,None]**2*S*(.05*pl[:,None])
        K=(b['b1']+u*f[:,None])**2
        std=paper.reconstruct(r,b,rate='fk',constants=s,angular_mu=mu)[0][:,1:]
        literal=paper.reconstruct(r,b,rate='fk',constants=s,angular_mu=mu,ir_compensation='printed_eq444')[0][:,1:]
        absent=paper.reconstruct(r,b,rate='fk',constants=s,angular_mu=mu,ir_compensation='none')[0][:,1:]
        np.testing.assert_allclose(literal-std,(1-K)*C,rtol=2e-12,atol=2e-12)
        np.testing.assert_allclose(absent-std,-K*C,rtol=2e-12,atol=2e-12)
        mp=paper.reconstruct(r,b,rate='fk',constants=s)[0][:,1:]
        expected=np.column_stack([np.sum(std*(w*eval_legendre(ell,mu))[None,:],axis=1)*(2*ell+1)/2 for ell in (0,2,4)])
        np.testing.assert_allclose(mp,expected,rtol=1e-13)

    def test_limits_and_signed_constant(self):
        r,b,s,*_=fixture(wiggles=False)
        for mode in ('kaiser','printed_eq444','none'):
            standard=paper.reconstruct(r,b,constants=s,ir_compensation=mode)[0]
            zero=paper.reconstruct(r,b,constants=s,ir_scale=0.)[0]
            np.testing.assert_allclose(standard,zero,rtol=2e-14,atol=1e-12)
            shot=paper.reconstruct(r,{**b,'pshotp':-123.},constants=s,ir_compensation=mode)[0]
            np.testing.assert_allclose(shot[:,1]-standard[:,1],-123.,rtol=1e-14)
            np.testing.assert_allclose(shot[:,2:],standard[:,2:],atol=2e-12)
        for options in ({'rate':'bad'},{'ir_compensation':'bad'},{'bao':0},{'ir_cutoff':-1},{'ir_scale':-1}):
            with self.assertRaises(ValueError): paper.reconstruct(r,b,constants=s,**options)


if __name__ == '__main__': unittest.main()

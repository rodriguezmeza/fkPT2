#!/usr/bin/env python3
"""Independent Gaussian FoG, signed-white-noise and zero-dispersion checks."""
from pathlib import Path
import sys
import unittest

import numpy as np

PROJECT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(PROJECT/'python'),str(PROJECT/'examples')]
import fit_symmetron_bao as bao
import fit_symmetron_fog as fog
import refit_symmetron_biases as core
import reproduce_symmetron_paper as paper
from test_ir_resummation import fixture


def template(q=0.,mu=None):
    r,pars,c,k,pk,f=fixture()
    linear=np.c_[k,pk,f,np.ones_like(k),r.kfunctions_nw[:,27]]
    model=bao.fast_template(core,r.kfunctions,r.kfunctions_nw,linear,r.f0,c,fog_variance=q,angular_mu=mu)
    return r,c,model


def angular(model,b,d,theta):
    return (model['angular_base_fk']@core.monomials(b,d)+model['angular_eft_fk']@theta[:3]
        +theta[3]*(model['angular_nlo_fk']@np.array([1.,b,b*b]))+theta[4])


class FoGTests(unittest.TestCase):
    def test_zero_dispersion_preserves_standard_ir(self):
        r,c,m=template();b,d=1.63,-.71;theta=np.array([31.,-9.,5.,-.8,-123.])
        pars={**core.biases(b,d),**dict(zip(core.NAMES,core.TRANSFORM@theta))}
        expected=paper.reconstruct(r,pars,rate='fk',constants=c)[0]
        np.testing.assert_allclose(core.spectrum(m,b,d,theta),expected,rtol=3e-13,atol=1e-11)

    def test_independent_damping_and_shot_convention(self):
        b,d=1.63,-.71;theta=np.array([31.,-9.,5.,-.8,-123.])
        pars={**core.biases(b,d),**dict(zip(core.NAMES,core.TRANSFORM@theta))}
        for q in (0.,.3,7.3,100.):
            r,c,m=template(q)
            expected=fog.direct_fog(paper,r,pars,c,q,m['mu'])
            np.testing.assert_allclose(angular(m,b,d,theta),expected,rtol=3e-13,atol=2e-11)
            mu,w=np.polynomial.legendre.leggauss(32)
            high=fog.direct_fog(paper,r,pars,c,q,mu)
            projected=np.column_stack([np.sum(high*(w*bao.eval_legendre(ell,mu))[None,:],axis=1)*(2*ell+1)/2 for ell in (0,2,4)])
            np.testing.assert_allclose(core.spectrum(m,b,d,theta)[:,1:],projected,rtol=2e-12,atol=2e-10)

    def test_signed_constant_noise_is_not_damped(self):
        b,d=1.63,-.71;theta=np.array([31.,-9.,5.,-.8,0.])
        for q in (0.,7.3,100.):
            r,c,m=template(q);old=core.spectrum(m,b,d,theta)
            signed=theta.copy();signed[4]=-321.;actual=core.spectrum(m,b,d,signed)
            np.testing.assert_allclose(actual[:,1]-old[:,1],-321.,atol=1e-12)
            np.testing.assert_array_equal(actual[:,2:],old[:,2:])
            np.testing.assert_allclose(angular(m,b,d,signed)-angular(m,b,d,theta),-321.,atol=2e-12)

    def test_variance_derivative_and_mu_symmetry(self):
        mu=np.array([-1.,-.6,0.,.6,1.]);b,d=1.63,-.71;theta=np.array([31.,-9.,5.,-.8,-123.])
        r,c,m=template(4.,mu);actual=angular(m,b,d,theta)
        np.testing.assert_allclose(actual,actual[:,::-1],rtol=2e-14,atol=2e-12)
        step=1e-4;hi=angular(template(4.+step,mu)[2],b,d,theta);lo=angular(template(4.-step,mu)[2],b,d,theta)
        expected=-r.kfunctions[:,0,None]**2*mu[None,:]**2*(actual-theta[4])
        np.testing.assert_allclose((hi-lo)/(2*step),expected,rtol=2e-8,atol=1e-8)
        zero=angular(template(0.,mu)[2],b,d,theta);plus=angular(template(step,mu)[2],b,d,theta)
        expected=-r.kfunctions[:,0,None]**2*mu[None,:]**2*(zero-theta[4])
        np.testing.assert_allclose((plus-zero)/step,expected,rtol=2e-6,atol=2e-8)
        self.assertGreater(float(np.max(abs(expected))),1.)

    def test_invalid_variances(self):
        for q in (-1.,np.inf,np.nan):
            with self.assertRaises(ValueError):template(q)


if __name__=='__main__':unittest.main()

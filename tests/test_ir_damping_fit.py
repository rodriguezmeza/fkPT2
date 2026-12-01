#!/usr/bin/env python3
"""Physical limits and independent assembly for a free IR variance amplitude."""
from pathlib import Path
import sys
import unittest

import numpy as np

PROJECT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(PROJECT/'python'),str(PROJECT/'examples')]
import fit_symmetron_bao as bao
import fit_symmetron_ir_damping as ir
import refit_symmetron_biases as core
import reproduce_symmetron_paper as paper
from test_ir_resummation import fixture


def template(amplitude=1.,damping=1.,wiggles=True):
    r,pars,constants,k,pk,f=fixture(amplitude,wiggles=wiggles)
    linear=np.c_[k,pk,f,np.ones_like(k),r.kfunctions_nw[:,27]]
    m=bao.fast_template(core,r.kfunctions,r.kfunctions_nw,linear,r.f0,ir.scaled_ir(constants,damping))
    return r,constants,m,k,pk,f


class DampingFitTest(unittest.TestCase):
    def test_variance_scaling_preserves_velocity_dispersion(self):
        original=dict(sigma2v=24.,Sigma2=22.,deltaSigma2=5.)
        for A in (0.,.2,1.,4.):
            scaled=ir.scaled_ir(original,A)
            self.assertEqual(scaled['sigma2v'],24.)
            self.assertEqual(scaled['Sigma2'],22.*A)
            self.assertEqual(scaled['deltaSigma2'],5.*A)
        self.assertEqual(original,dict(sigma2v=24.,Sigma2=22.,deltaSigma2=5.))
        for A in (-1.,np.nan,np.inf):
            with self.assertRaises(ValueError):ir.scaled_ir(original,A)

    def test_independent_multipoles_and_angular_assembly(self):
        b,d=1.63,-.71;theta=np.array([31.,-9.,5.,-.8,-123.])
        pars={**core.biases(b,d),**dict(zip(core.NAMES,core.TRANSFORM@theta))}
        for damping in (0.,.2,1.,4.):
            r,c,m,*_=template(damping=damping)
            expected=paper.reconstruct(r,pars,rate='fk',constants=c,ir_scale=damping)[0]
            actual=core.spectrum(m,b,d,theta)
            np.testing.assert_allclose(actual,expected,rtol=3e-13,atol=1e-11)
            mu=m['mu'];angle=m['angular_base_fk']@core.monomials(b,d)+m['angular_eft_fk']@theta[:3]
            angle+=theta[3]*(m['angular_nlo_fk']@np.array([1.,b,b*b]))+theta[4]
            expected=paper.reconstruct(r,pars,rate='fk',constants=c,ir_scale=damping,angular_mu=mu)[0][:,1:]
            np.testing.assert_allclose(angle,expected,rtol=2e-13,atol=1e-11)

    def test_one_loop_spt_limit_for_free_damping(self):
        # Correct compensation cancels the O(lambda^2) change for ANY fixed
        # positive damping amplitude when P_L -> lambda P_L.
        for damping in (.2,1.,4.):
            errors=[]
            for amplitude in (.002,.001,.0005):
                r,c,m,k,pk,f=template(amplitude,damping)
                b=1.6;u=m['mu'][None,:]**2
                spt=(b+u*f[:,None])**2*pk[:,None]
                spt+=amplitude**2*(b*b*np.array([120.,80.,50.])[:,None]
                    +2*u*r.f0*b*np.array([90.,60.,40.])[:,None]
                    +u*u*r.f0**2*np.array([70.,50.,30.])[:,None])
                actual=m['angular_base_fk']@core.monomials(b,0.)
                errors.append(float(np.max(abs(actual-spt))))
            np.testing.assert_allclose(np.array(errors[:-1])/errors[1:],8.,rtol=.015)

    def test_zero_damping_spt_and_no_wiggle_invariance(self):
        r,c,m,k,pk,f=template(damping=0.)
        u=m['mu'][None,:]**2;b=1.6
        spt=(b+u*f[:,None])**2*pk[:,None]
        spt+=b*b*r.kfunctions[:,1,None]+2*u*r.f0*b*r.kfunctions[:,2,None]+u*u*r.f0**2*r.kfunctions[:,3,None]
        np.testing.assert_allclose(m['angular_base_fk']@core.monomials(b,0.),spt,rtol=2e-14,atol=2e-12)
        theta=np.array([31.,-9.,5.,-.8,-123.]);reference=None
        for damping in (0.,.2,1.,4.):
            r,c,m,*_=template(damping=damping,wiggles=False)
            actual=core.spectrum(m,1.63,-.71,theta)
            if reference is None:reference=actual
            else:np.testing.assert_allclose(actual,reference,rtol=3e-14,atol=2e-12)


if __name__=='__main__':unittest.main()

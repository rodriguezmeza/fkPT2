#!/usr/bin/env python3
"""Input-BAO physics checks on a synthetic spectrum; no native build required.

The real-solver interpolation and fitted-multipole checks live in the
example's --stage validate and are saved with the scientific outputs.
"""
from pathlib import Path
from types import SimpleNamespace
import sys
import tempfile
import unittest

import numpy as np
from scipy.integrate import simpson
from scipy.interpolate import CubicSpline
from scipy.optimize import brentq

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'examples'))
from fit_symmetron_bao import Spectrum, change_zero_lag


def quadrature(k):
    x,w=np.polynomial.legendre.leggauss(16)
    half=np.diff(k)/2;mid=(k[1:]+k[:-1])/2
    return (mid[:,None]+half[:,None]*x).ravel(),(half[:,None]*w).ravel()


class InputBAOTest(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup)
        root=Path(self.tmp.name);k=np.geomspace(1e-5,10,800)
        smooth=4e4*k*np.exp(-k);pk=smooth*(1+.07*np.sin(90*k)*np.exp(-(k/.45)**2))
        linear=np.c_[k,pk,np.full_like(k,.75),np.full_like(k,.8),smooth]
        self.k=k;self.pk=pk;self.smooth=smooth
        for model,boost in (('LCDM',1.),('F6',1+.1*k/(1+k)),('Symmetron',1+.16*k*k/(1+k*k))):
            folder=root/'halos1'/model;folder.mkdir(parents=True)
            table=linear.copy();table[:,1]*=boost;table[:,4]*=boost
            if model!='LCDM':table[:,2]+=.03*k/(1+k)
            np.savetxt(folder/'linear.txt',table)
        (root/'class').mkdir();np.savetxt(root/'class/paper_refit_z1_pk.dat',np.c_[k,2*pk])
        np.savetxt(root/'class/z05.dat',np.c_[k,pk])
        record=dict(input=str(root/'class/z05.dat'),results={'halos1':{m:{'f0':.75} for m in ('F6','Symmetron')}})
        self.s=Spectrum(root,record,SimpleNamespace(quadrature_intervals=quadrature))

    def test_identity_smooth_limit_and_fixed_growth_boost(self):
        for m in ('F6','Symmetron'):
            f,n=self.s.powers(m,1.,1.)
            np.testing.assert_allclose(f,self.s.linears[m][:,1],rtol=2e-14)
            f,n=self.s.powers(m,1.08,0.)
            np.testing.assert_array_equal(f,n)
        # A common seed modification preserves the model's MG/GR boost at
        # the original k; the boost itself must not receive the BAO dilation.
        full,_=self.s.powers('Symmetron',1.06,.72)
        gr=self.s.norm(1.06,.72)*self.s.nw*(1+.72*self.s.wiggle(1.06))
        np.testing.assert_allclose(full/gr,self.s.linears['Symmetron'][:,1]/self.pk,rtol=3e-14)

    def test_sigma8_with_independent_dense_integration(self):
        q=np.geomspace(self.k[0],self.k[-1],100001);x=8*q
        W=3*(np.sin(x)-x*np.cos(x))/x**3
        def variance(pk):
            return simpson(2*q*q*W*W*CubicSpline(self.k,pk,bc_type='natural')(q),x=q)/(2*np.pi**2)
        target=variance(self.pk)
        for alpha,A in ((1.,0.),(.92,.6),(1.034,.856),(1.13,2.7)):
            gr=self.s.norm(alpha,A)*self.s.nw*(1+A*self.s.wiggle(alpha))
            self.assertAlmostEqual(variance(gr)/target,1.,delta=2e-9)

    def test_dilation_direction_and_amplitude(self):
        # The first positive sine zero moves to a larger k when alpha>1.
        zero=brentq(self.s.osp,.03,.04);alpha=1.07
        shifted=brentq(lambda k:self.s.osp(k/alpha),.03,.045)
        self.assertAlmostEqual(shifted/zero,alpha,places=10)
        full,smooth=self.s.powers('F6',alpha,.63)
        np.testing.assert_allclose(full/smooth-1,.63*self.s.wiggle(alpha),atol=4e-16)

    def test_velocity_integral_and_zero_lag_conversion(self):
        full,_=self.s.powers('F6',1.034,.856)
        q=np.geomspace(self.k[0],self.k[-1],100001)
        f=CubicSpline(self.k,self.s.linears['F6'][:,2],bc_type='natural')(q)
        integral=simpson((f/.75)**2*CubicSpline(self.k,full,bc_type='natural')(q),x=q)/(6*np.pi**2)
        self.assertAlmostEqual(self.s.velocity_variance('F6',1.034,.856)/integral,1.,delta=2e-9)
        raw=np.zeros((3,30));raw[:,0]=[.05,.1,.17];raw[:,27]=[700.,400.,200.];raw[:,28]=[.76,.8,.84]
        changed=change_zero_lag(raw,24.,31.,.75)
        restored=change_zero_lag(changed,31.,24.,.75)
        np.testing.assert_allclose(restored,raw,atol=1e-13)
        k=raw[:,0];r=raw[:,28]/.75
        for column,factor in ((12,1.),(14,2*r),(17,r*r)):
            np.testing.assert_allclose(changed[:,column],k*k*(24-31)*raw[:,27]*factor)


if __name__=='__main__':unittest.main()

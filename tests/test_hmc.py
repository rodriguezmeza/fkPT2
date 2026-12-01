#!/usr/bin/env python3
"""Native reverse gradients, full-prior Jacobians and corrected HMC/NUTS."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'python'));sys.path.insert(0,str(ROOT/'tests'))
from fkpt2_hmc import BoundedCoordinates,EmulatorDensity,GradientEmulator,leapfrog,sample,state_at
from fkpt2_emulator import export_model


def network(activation,transform='linear',pca=False):
    rng=np.random.default_rng(563)
    state={'model_family':'single_mlp','param_columns':['x','y'],'bounds':[[.1,2.],[.2,3.]],
        'param_mean':[.8,1.1],'param_std':[.5,.6],'input_whitening':[[1.2,.3],[-.1,.8]],
        'coefs':[rng.normal(0,.2,(2,5)).tolist(),rng.normal(0,.2,(5,3)).tolist()],
        'intercepts':[[.1]*5,[.2,.3,.1]],'betas':[[1.2]*5],'gammas':[[.2]*5],
        'activation':activation,'target_mean':[.3,.2,.1],'target_std':[.5,.6,.4],
        'target_scale':[.4,.3,.6],'target_floor':.001,'target_transform':transform}
    if pca:state.update(use_pca_targets=True,coeff_mean=[.1,.2,.3],coeff_std=[.8,.9,.7],
                        pca_components=[[1.,.2,.1],[.1,.8,.2],[.2,.1,1.1]],pca_mean=[.1]*3)
    return state


class GradientTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.directory=tempfile.TemporaryDirectory();cls.folder=Path(cls.directory.name)
        cls.library=cls.folder/'emulator.so'
        subprocess.run(['cc','-O2','-std=c11','-shared','-fPIC','-I'+str(ROOT/'include'),
            str(ROOT/'addons/emulator/emulator.c'),'-lm','-o',str(cls.library)],check=True)
    @classmethod
    def tearDownClass(cls):cls.directory.cleanup()

    def test_native_vjp_matches_independent_finite_differences(self):
        for activation in ['identity','relu','tanh','logistic','gated']:
            for transform in ['linear','arcsinh_std','log10_positive']:
                for pca in [False,True]:
                    with self.subTest(activation=activation,transform=transform,pca=pca):
                        path=self.folder/'model.fkem';export_model(network(activation,transform,pca),path)
                        model=GradientEmulator(path,self.library);point=np.array([.9,1.2]);cot=np.array([.4,-.2,.7])
                        expected=[]
                        for j in range(2):
                            delta=np.eye(2)[j]*1e-5
                            expected.append(cot@(model.predict(point+delta)-model.predict(point-delta))/(2e-5))
                        np.testing.assert_allclose(model.vjp(point,cot),expected,rtol=2e-7,atol=2e-10)
                        with self.assertRaises(ValueError):model.vjp(point,[np.nan,0,0])

    def test_full_density_gradient_and_prior_jacobians(self):
        path=self.folder/'density.fkem';export_model(network('gated','arcsinh_std'),path)
        model=GradientEmulator(path,self.library)
        coordinates=BoundedCoordinates(model.names,model.bounds,{'x':'log','y':'log1p'},
            mean=[.1,-.2],factor=[[.8,0],[.3,1.1]])
        covariance=np.array([[.2,.03,0],[.03,.3,.02],[0,.02,.1]])
        for policy in [{'kind':'hartlap','precision_scale':.97},{'kind':'sellentin_heavens','mocks':150}]:
            density=EmulatorDensity(model,[.2,.3,.1],covariance,policy,
                {'x':{'kind':'log_uniform'},'y':{'kind':'gaussian','mean':1.2,'sigma':.4}},coordinates)
            z=np.array([.2,-.4]);value,gradient=density(z);numerical=[]
            for j in range(2):
                delta=np.eye(2)[j]*1e-5
                numerical.append((density(z+delta)[0]-density(z-delta)[0])/2e-5)
            np.testing.assert_allclose(gradient,numerical,rtol=1e-7,atol=1e-8)
            physical,jac,_,_=coordinates.decode_with_jacobian(z)
            np.testing.assert_allclose(coordinates.encode(physical),z,atol=1e-14)
            matrix=np.column_stack([(coordinates.decode(z+np.eye(2)[j]*1e-5)-coordinates.decode(z-np.eye(2)[j]*1e-5))/2e-5 for j in range(2)])
            self.assertAlmostEqual(jac,np.linalg.slogdet(matrix)[1],places=8)
            self.assertTrue(np.isfinite(value))

    def test_prior_support_cannot_exceed_neural_proposal_support(self):
        path=self.folder/'support.fkem';export_model(network('gated'),path)
        model=GradientEmulator(path,self.library)
        coordinates=BoundedCoordinates(model.names,[[.05,2.],[.2,3.]])
        with self.assertRaisesRegex(ValueError,'complete coordinate prior'):
            EmulatorDensity(model,[0,0,0],np.eye(3),{'kind':'gaussian','precision_scale':1},None,coordinates)
        with self.assertRaisesRegex(ValueError,'undefined at a prior bound'):
            BoundedCoordinates(['x'],[[0,1]],{'x':'log'})


class SamplerTests(unittest.TestCase):
    def test_leapfrog_reverses_position_and_momentum(self):
        precision=np.array([[2.,.3],[.3,1.]])
        density=lambda q:(-.5*q@precision@q,-precision@q)
        start=state_at(density,np.array([.4,-.8]));p=np.array([.2,.5]);state=start;momentum=p.copy()
        for _ in range(12):state,momentum=leapfrog(density,state,momentum,.07)
        for _ in range(12):state,momentum=leapfrog(density,state,momentum,-.07)
        np.testing.assert_allclose(state.position,start.position,atol=1e-14)
        np.testing.assert_allclose(momentum,p,atol=1e-14)

    def test_hmc_and_nuts_recover_correlated_gaussian(self):
        covariance=np.array([[1.,.7],[.7,1.4]]);precision=np.linalg.inv(covariance);mean=np.array([.4,-.3])
        def density(q):
            difference=q-mean;return -.5*difference@precision@difference,-precision@difference
        for method in ['hmc','nuts']:
            with self.subTest(method=method):
                draws,_,info=sample(density,np.zeros(2),draws=3500,warmup=400,seed=342,method=method)
                retained=draws[400:]
                np.testing.assert_allclose(retained.mean(axis=0),mean,atol=.09)
                np.testing.assert_allclose(np.cov(retained,rowvar=False),covariance,atol=.15)
                self.assertEqual(len({d['step_size'] for d in info[400:]}),1)
                self.assertFalse(any(d['divergent'] for d in info[400:]))

    def test_endpoint_correction_recovers_discontinuous_target(self):
        # The trajectory density is smooth; the target jumps at the fallback
        # boundary. Its positive-side probability is analytically logistic(1).
        density=lambda q:(-.5*q@q,-q)
        target=lambda q:-.5*q@q+float(q[0]>0)
        expected=1/(1+np.exp(-1.))
        for method in ['hmc','nuts']:
            draws,_,_=sample(density,np.array([.2]),draws=6000,warmup=400,seed=957,method=method,target=target)
            self.assertAlmostEqual(float(np.mean(draws[400:,0]>0)),expected,delta=.035)


if __name__=='__main__':unittest.main()

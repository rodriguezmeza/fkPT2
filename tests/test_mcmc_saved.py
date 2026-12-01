#!/usr/bin/env python3
"""Saved-model checkpoint invariants, including transformed physical densities."""
import importlib.util
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

PROJECT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(PROJECT/'examples/gsm_emulator_mcmc'))
import sample_saved as saved
import sampling_noise as noise
import posterior_train as posterior_training


class CheckpointTests(unittest.TestCase):
    def test_posterior_design_covers_tails_without_changing_priors(self):
        rng=np.random.default_rng(932)
        points=rng.multivariate_normal([.5,.5],[[.005,.0045],[.0045,.005]],size=4000)
        bounds=np.array([[0.,1.],[0.,1.]])
        old=posterior_training.geometry(points,bounds,1.5)
        x,labels,region=posterior_training.design_points(points,bounds,old,
            samples=192,seed=53,radius=3.,shell_radius=4.)
        same=posterior_training.design_points(points,bounds,old,samples=192,seed=53,radius=3.,shell_radius=4.)
        np.testing.assert_array_equal(x,same[0])
        self.assertEqual(len(np.unique(x,axis=0)),len(x))
        self.assertTrue(np.all((x>=bounds[:,0])&(x<=bounds[:,1])))
        r=posterior_training.radii(x,bounds,region)
        self.assertGreater(np.mean(r[labels=='sobol_shell']),2.5)
        self.assertTrue(np.all(r<=4.))
        self.assertEqual(region['radius'],3.)
        np.testing.assert_allclose(bounds,[[0.,1.],[0.,1.]])

    def test_block_bootstrap_detects_autocorrelation_missed_by_iid_resampling(self):
        rng=np.random.default_rng(761)
        series=rng.normal(size=(2,4,5000,1))
        for i in range(1,5000):series[:,:,i]=.98*series[:,:,i-1]+np.sqrt(1-.98**2)*series[:,:,i]
        result=noise.paired_analysis(series[0],series[1],np.zeros((4,5000)),['x'],
                                     block_lengths=[1,256],replicates=64)
        independent=result['bootstrap']['1']['parameters']['x']['residual_median_mcse_sigma']
        blocked=result['bootstrap']['256']['parameters']['x']['residual_median_mcse_sigma']
        self.assertGreater(blocked,3*independent)

    def test_importance_reweighting_recovers_known_normal_target_shift(self):
        rng=np.random.default_rng(731)
        direct=rng.normal(size=(4,12000,1));emulator=rng.normal(.03,1.,size=direct.shape)
        ratio=.03*direct[:,:,0]-.5*.03**2
        result=noise.paired_analysis(direct,emulator,ratio,['x'],block_lengths=[64],replicates=32)
        parameter=result['parameters']['x']
        self.assertAlmostEqual(parameter['reweighted_mean_shift_sigma'],.03,delta=.0015)
        self.assertAlmostEqual(parameter['reweighted_median_shift_sigma'],.03,delta=.006)
        self.assertGreater(result['raw_weight_concentration_fraction'],.99)

    def test_identical_likelihoods_have_zero_paired_shift_and_uncertainty(self):
        rng=np.random.default_rng(51)
        direct=rng.normal(size=(4,700,2));emulator=rng.normal(size=direct.shape)
        result=noise.paired_analysis(direct,emulator,np.zeros(direct.shape[:2]),['x','y'],
                                     block_lengths=[32,128],replicates=32)
        for parameter in result['parameters'].values():
            self.assertEqual(parameter['reweighted_median_shift_sigma'],0.)
            self.assertAlmostEqual(parameter['reweighted_mean_shift_sigma'],0.,delta=1e-13)
        for block in result['bootstrap'].values():
            for parameter in block['parameters'].values():
                self.assertEqual(parameter['paired_target_median_mcse_sigma'],0.)
                self.assertGreater(parameter['residual_median_mcse_sigma'],0.)

    def test_interrupted_transformed_checkpoint_resumes_exactly(self):
        transforms={'names':['amplitude','bias'],'transforms':{'amplitude':'log','bias':'log1p'}}
        coordinates=saved.example.SamplerCoordinates(transforms['names'],transforms['transforms'])
        class Target:
            evaluations=0
            stop=None
            def __call__(self,point):
                self.evaluations+=1
                if self.stop is not None and self.evaluations==self.stop:
                    raise RuntimeError('simulated interruption')
                z=coordinates.encode(point)
                return -.5*z@z-np.sum(z) if np.all(np.abs(z)<3) else -np.inf
        physical=Target();target=saved.example.CoordinateLikelihood(physical,coordinates)
        proposal=np.array([[.3,.1],[.1,.4]]);initial=np.array([1.,0.]);seed=[351,71,2]
        full=saved.example.metropolis(target,coordinates.encode(initial)[None,:],proposal,
                                      steps=157,seed=seed)
        expected=coordinates.decode(full[0][0]);expected_logp=full[1][0]-full[0][0].sum(axis=1)
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'checkpoint.npz'
            task=(0,initial,proposal,157,seed,'test',50,str(path),transforms,'test fingerprint')
            interrupted=Target();interrupted.stop=66
            with patch.object(saved.example,'_WORKER_LIKELIHOOD',saved.example.CoordinateLikelihood(interrupted,coordinates)):
                with self.assertRaisesRegex(RuntimeError,'simulated interruption'):saved.chain_worker(task)
            with np.load(path) as checkpoint:self.assertEqual(len(checkpoint['chain']),50)
            resumed=Target()
            with patch.object(saved.example,'_WORKER_LIKELIHOOD',saved.example.CoordinateLikelihood(resumed,coordinates)):
                saved.chain_worker(task)
                before=resumed.evaluations;saved.chain_worker(task)
                self.assertEqual(resumed.evaluations,before)
            with np.load(path,allow_pickle=False) as checkpoint:
                np.testing.assert_array_equal(checkpoint['chain'],expected)
                np.testing.assert_array_equal(checkpoint['log_probability'],expected_logp)
                self.assertEqual(int(checkpoint['solver_evaluations']),158)
                self.assertEqual(int(checkpoint['accepted']),round(full[2][0]*157))
            changed=(*task[:-1],'different fingerprint')
            with self.assertRaisesRegex(ValueError,'differs'):saved.chain_worker(changed)


if __name__=='__main__':unittest.main()

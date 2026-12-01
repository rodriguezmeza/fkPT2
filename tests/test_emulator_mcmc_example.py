#!/usr/bin/env python3
"""Check the example sampler and diagnostics against known distributions."""
import importlib.util
import json
import sys
from pathlib import Path
import unittest
from unittest.mock import patch
from types import SimpleNamespace

import numpy as np

PROJECT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('gsm_mcmc_example', PROJECT/'examples/gsm_emulator_mcmc/run.py')
example = importlib.util.module_from_spec(spec)
spec.loader.exec_module(example)


class SamplerTests(unittest.TestCase):
    def test_checkpoint_continuation_matches_uninterrupted_chain_exactly(self):
        calls = []
        def logp(theta):
            calls.append(1)
            return -.5*np.dot(theta, theta) if np.all(np.abs(theta)<2) else -np.inf
        initial = np.array([[.2,-.3],[-.2,.3]])
        proposal = np.array([[.5,.1],[.1,.8]])
        full = example.metropolis(logp,initial,proposal,steps=157,seed=351,return_state=True)
        first = example.metropolis(logp,initial,proposal,steps=63,seed=351,return_state=True)
        checkpoint = first[3]
        calls.clear()
        second = example.metropolis(logp,checkpoint['position'],proposal,steps=94,seed=999,
            rng_state=json.loads(json.dumps(checkpoint['rng_state'])),
            initial_log_probability=checkpoint['log_probability'],return_state=True)
        np.testing.assert_array_equal(np.concatenate([first[0],second[0]],axis=1),full[0])
        np.testing.assert_array_equal(np.concatenate([first[1],second[1]],axis=1),full[1])
        np.testing.assert_array_equal(first[3]['accepted']+second[3]['accepted'],full[3]['accepted'])
        self.assertEqual(len(calls),2*94)

    def test_log_coordinates_include_the_density_jacobian(self):
        coordinate = example.SamplerCoordinates(['amplitude','bias'], {'amplitude':'log','bias':'log1p'})
        physical = np.array([[2., 3.],[4., 1.]])
        np.testing.assert_allclose(coordinate.decode(coordinate.encode(physical)),physical,rtol=1e-14)
        likelihood = lambda p: -p[0]-2*p[1]
        wrapped = example.CoordinateLikelihood(likelihood,coordinate)
        self.assertAlmostEqual(wrapped(np.log([2.,4.])), -2-6+np.log(8.))
        # A uniform density on positive x becomes proportional to exp(log x).
        single = example.SamplerCoordinates(['x'],{'x':'log'})
        target = example.CoordinateLikelihood(lambda p:0. if .1<=p[0]<=2 else -np.inf,single)
        draws,_,_ = example.metropolis(target,np.log([[.5],[1.5]]),[[.7]],steps=12000,seed=215)
        self.assertAlmostEqual(single.decode(draws[:,1000:]).mean(),1.05,delta=.04)

    def test_independent_chain_worker_preserves_seed_and_solver_counts(self):
        class Likelihood:
            evaluations = 0
            def __call__(self, theta):
                self.evaluations += 1
                return -.5*np.dot(theta, theta)
        likelihood = Likelihood()
        initial, proposal = np.array([.2, -.3]), np.eye(2)*.4
        with patch.object(example, '_WORKER_LIKELIHOOD', likelihood):
            actual = example.worker_chain((2, initial, proposal, 100, 35, 'test'))
        expected = example.metropolis(lambda x:-.5*np.dot(x,x), initial[None,:], proposal, steps=100, seed=37)
        np.testing.assert_array_equal(actual[0], expected[0][0])
        np.testing.assert_array_equal(actual[1], expected[1][0])
        self.assertEqual(actual[2], expected[2][0])
        self.assertEqual(actual[3], 101)

    def test_batch_evaluation_has_identical_chain_and_serializable_counts(self):
        def logp(theta):
            return -.5*np.dot(theta, theta)
        initial = np.array([[.2, .3], [-.2, -.3]])
        a = example.metropolis(logp, initial, np.eye(2), steps=100, seed=35)
        b = example.metropolis(logp, initial, np.eye(2), steps=100, seed=35,
                               evaluate_batch=lambda points: [logp(p) for p in points])
        for x, y in zip(a, b):
            np.testing.assert_array_equal(x, y)
        class Pool:
            def map(self, function, points):
                return map(function, points)
        evaluator = example.ParallelLikelihood(Pool(), np.array([[-1,1],[-1,1]]))
        with patch.object(example, '_WORKER_LIKELIHOOD', logp):
            evaluator(initial)
        self.assertEqual(json.loads(json.dumps({'calls': evaluator.evaluations}))['calls'], 2)

    def test_cosmological_parameters_reach_class_and_nuisance_parameters_reach_gsm(self):
        design = json.loads((PROJECT/'examples/gsm_emulator_mcmc/cosmology.json').read_text())['design']
        with patch.dict(sys.modules, {'fkpt2': SimpleNamespace()}):
            direct = example.DirectGSM(design)
        seen = []
        def compute(cosmology, redshift, settings):
            seen.append((dict(cosmology), redshift, dict(settings)))
            return SimpleNamespace(gsm=np.column_stack([direct.s, np.ones((len(direct.s), 3))]))
        with patch('fkpt2_emulator.compute_gsm_from_class', side_effect=compute):
            direct.predict([.66, .115, .6, 3.])
            direct.predict([.68, .125, .7, 5.])
        self.assertEqual(len(seen), 2)
        self.assertEqual(seen[0][0]['h'], .66)
        self.assertEqual(seen[1][0]['omega_cdm'], .125)
        self.assertEqual(seen[1][2]['s2eft'], 5.)
        self.assertEqual(seen[0][2]['clpt_b1'], .6)
        self.assertNotIn('class.h', seen[0][2])
        self.assertNotIn('Om', seen[0][2])
        self.assertEqual(design['class']['omega_b'], .02237)
        self.assertNotIn('h', design['class'])

    def test_class_dispatch_uses_native_or_classy_with_the_same_inputs(self):
        from fkpt2_emulator import compute_gsm_from_class
        captured = []
        def native_compute(*, paramfile, parameters):
            captured.append((Path(paramfile).read_text(), parameters))
            return 'native'
        native = SimpleNamespace(available_addons=lambda: ['class'], compute=native_compute)
        with patch.dict(sys.modules, {'fkpt2': native}):
            self.assertEqual(compute_gsm_from_class({'h':.68,'omega_cdm':.125}, .5, {'gsm':True}), 'native')
        self.assertIn('h = 0.68', captured[0][0])
        self.assertIn('z_pk = 0.5', captured[0][0])
        fallback = SimpleNamespace(available_addons=lambda: [], compute_from_class=lambda *a, **k: None)
        with patch.dict(sys.modules, {'fkpt2': fallback}), \
             patch.object(fallback, 'compute_from_class', return_value='classy') as compute:
            self.assertEqual(compute_gsm_from_class({'h':.68}, .5, {'gsm':True}), 'classy')
            compute.assert_called_once_with({'h':.68}, redshift=.5, parameters={'gsm':True})

    def test_proposal_scaling_handles_primordial_amplitudes(self):
        bounds = np.array([[.6, .8], [1.8e-9, 2.4e-9]])
        model = SimpleNamespace(bounds=bounds, predict=lambda p: np.array([p[0], p[1]/1e-9]))
        covariance = example.proposal_covariance(model, np.eye(2)*.01)
        factor = np.linalg.cholesky(covariance)
        self.assertTrue(np.all(np.isfinite(factor)))
        self.assertGreater(covariance[0,0], 0)
        self.assertGreater(covariance[1,1], 0)

    def test_recovers_correlated_gaussian_and_is_reproducible(self):
        mean = np.array([.3, -.5])
        covariance = np.array([[1, .6], [.6, 2.]])
        precision = np.linalg.inv(covariance)

        def logp(theta):
            r = theta-mean
            return -.5*r @ precision @ r

        initial = np.random.default_rng(71).normal(size=(4, 2))
        proposal = 2.38**2/2*covariance
        draws, log_prob, acceptance = example.metropolis(logp, initial, proposal, steps=6000, seed=72)
        flat = draws[:, 1000:].reshape(-1, 2)
        np.testing.assert_allclose(flat.mean(axis=0), mean, atol=.06)
        np.testing.assert_allclose(np.cov(flat.T), covariance, atol=.12)
        self.assertTrue(np.all((acceptance > .2) & (acceptance < .6)))
        rhat, ess = example.chain_diagnostics(draws[:, 1000:])
        self.assertLess(max(rhat), 1.02)
        self.assertGreater(min(ess), 500)
        repeat = example.metropolis(logp, initial, proposal, steps=6000, seed=72)
        np.testing.assert_array_equal(draws, repeat[0])
        np.testing.assert_array_equal(log_prob, repeat[1])

    def test_box_prior_and_cached_rejections(self):
        bounds = np.array([[0., 1.]])
        calls = []

        def logp(theta):
            calls.append(theta.copy())
            return 0. if example.within_bounds(theta, bounds) else -np.inf

        draws, _, accepted = example.metropolis(logp, [[.2], [.8]], [[4.]], steps=2000, seed=28)
        self.assertTrue(np.all((draws >= 0) & (draws <= 1)))
        self.assertEqual(len(calls), 2*(2000+1))
        # Rejected draws repeat their current state, not a clipped boundary.
        self.assertFalse(np.any(draws == 0) or np.any(draws == 1))
        self.assertGreater(np.count_nonzero(np.diff(draws, axis=1) == 0), 1000)
        self.assertTrue(np.all(accepted < .3))

    def test_diagnostics_distinguish_independence_autocorrelation_and_stuck_chains(self):
        rng = np.random.default_rng(518)
        independent = rng.normal(size=(4, 2000, 1))
        correlated = np.zeros_like(independent)
        for i in range(1, 2000):
            correlated[:, i] = .95*correlated[:, i-1] + independent[:, i]
        r1, e1 = example.chain_diagnostics(independent)
        r2, e2 = example.chain_diagnostics(correlated)
        self.assertLess(r1[0], 1.02)
        self.assertGreater(e1[0], 4000)
        self.assertLess(e2[0], e1[0]/10)
        stuck = np.repeat(np.arange(4)[:, None, None], 100, axis=1)
        r3, e3 = example.chain_diagnostics(stuck)
        self.assertEqual(r3, [None])
        self.assertEqual(e3, [0.])
        self.assertGreater(r2[0], r1[0])


if __name__ == '__main__':
    unittest.main()

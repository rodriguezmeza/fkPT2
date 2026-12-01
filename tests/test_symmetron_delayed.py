"""Check the invariant native target, including deliberately biased surrogates."""
import importlib.util
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'examples/symmetron_emulator_mcmc'))
try:
    from delayed_acceptance import log_accept, surrogate_transition, NativeCorrectedMCMC
    from cobaya.run import run
    HAS_COBAYA = True
except ImportError:
    HAS_COBAYA = False


@unittest.skipUnless(HAS_COBAYA, 'Optional Cobaya is unavailable')
class DelayedTests(unittest.TestCase):
    def test_multistep_correction_satisfies_detailed_balance(self):
        # Verify the entire transition matrix independently of simulation error.
        surrogate = np.array([.1, .3, .6])
        native = np.array([.65, .25, .10])
        kernel = np.zeros((3, 3))
        for i in range(3):
            for j in range(3):
                if i != j:
                    kernel[i,j] = .3*min(1, surrogate[j]/surrogate[i])
            kernel[i,i] = 1-kernel[i].sum()
        for steps in (1, 4, 12):
            proposal = np.linalg.matrix_power(kernel, steps)
            target = np.zeros_like(kernel)
            for i in range(3):
                for j in range(3):
                    if i != j:
                        ratio = (native[j]/native[i])/(surrogate[j]/surrogate[i])
                        target[i,j] = proposal[i,j]*min(1, ratio)
                target[i,i] = 1-target[i].sum()
            np.testing.assert_allclose(native[:,None]*target, native[None,:]*target.T, atol=2e-16)
            np.testing.assert_allclose(native@target, native, atol=2e-16)

    def test_biased_surrogate_cannot_shift_the_native_target(self):
        rng = np.random.default_rng(361)
        exact = lambda x: -.5*float(x@x)
        approximate = lambda x: -.5*float((x-1.5)@(x-1.5))/1.8**2
        x = np.zeros(1)
        result = []
        for _ in range(40000):
            before = approximate(x)
            y, after, _ = surrogate_transition(x, before, approximate, np.array([[1.]]), rng, 4)
            if log_accept((exact(y)-exact(x))-(after-before), rng):
                x = y
            result.append(x.copy())
        samples = np.array(result[4000:])[:,0]
        self.assertLess(abs(samples.mean()), .06)
        self.assertLess(abs(samples.std()-1), .06)
        self.assertGreater(np.mean(np.diff(samples) == 0), .1)

    def test_nonfinite_surrogate_ratio_is_rejected_loudly(self):
        with self.assertRaises(ValueError):
            log_accept(np.nan, np.random.default_rng(1))

    def test_cobaya_records_native_logposteriors_and_rejection_weights(self):
        class TestSampler(NativeCorrectedMCMC):
            def _load_surrogate(self):
                self._names = ('x',)
            def _approximate(self, point):
                if abs(point[0]) > 6:
                    return -np.inf
                return -.5*((point[0]-1.5)/1.8)**2
        globals()['TestSampler'] = TestSampler
        with tempfile.TemporaryDirectory() as folder:
            info = dict(params={'x':dict(prior={'min':-6.,'max':6.}, ref=-1., proposal=.6)},
                likelihood={'native':lambda x: -.5*x*x},
                sampler={__name__+'.TestSampler':dict(burn_in=100, max_samples=5000,
                    learn_proposal=False, subchain_steps=4, direct_fraction=.15,
                    measure_speeds=False, Rminus1_stop=0, seed=983)},
                output=str(Path(folder)/'chain'), debug=False)
            _, sampler = run(info)
            sample = sampler.products()['sample']
            x = sample['x'].to_numpy()
            weights = sample['weight'].to_numpy()
            np.testing.assert_allclose(sample['chi2'], x*x, rtol=1e-12, atol=1e-12)
            np.testing.assert_allclose(sample['minuslogpost'], .5*x*x+np.log(12), rtol=1e-12)
            self.assertTrue(np.all(weights == np.rint(weights)))
            self.assertGreater(weights.max(), 1)
            self.assertLess(abs(np.average(x, weights=weights)), .09)
            self.assertLess(abs(np.average(x*x, weights=weights)-1), .12)
            self.assertGreater(sampler._counts['correction_attempts'], 1000)
            dumped = np.atleast_2d(np.loadtxt(Path(folder)/'chain.1.txt'))
            np.testing.assert_array_equal(dumped, sample.data.to_numpy())


if __name__ == '__main__':
    unittest.main()

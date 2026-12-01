"""Statistical checks for weighted-chain convergence diagnostics."""
import importlib.util
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('symmetron_report', ROOT/'examples/symmetron_emulator_mcmc/report.py')
report = importlib.util.module_from_spec(spec)
spec.loader.exec_module(report)
HAS_ARVIZ = importlib.util.find_spec('arviz') is not None


class ChainReaderTests(unittest.TestCase):
    def test_rejections_are_restored_in_chronological_order(self):
        values = np.array([[10., 11.], [20., 21.], [30., 31.]])
        weights = np.array([3., 2., 4.])
        expanded = np.repeat(values, weights.astype(int), axis=0)
        for count in range(1, 10):
            np.testing.assert_array_equal(report.expand_tail(values, weights, count), expanded[-count:])
        with self.assertRaises(ValueError):
            report.expand_tail(values, [3., 2.2, 4.], 5)

    def test_weighted_quantiles_match_expanded_distribution(self):
        values = np.array([1., 4., 2., 3.])
        weights = np.ones(4)
        probabilities = [.125, .375, .625, .875]
        np.testing.assert_allclose(report.weighted_quantile(values, weights, probabilities),
                                   np.quantile(values, probabilities))
        weights = np.array([100,1,10,2])
        np.testing.assert_allclose(report.weighted_quantile(values, weights, probabilities),
                                   np.quantile(np.repeat(values,weights), probabilities))

    def test_balanced_population_compression_preserves_every_iteration(self):
        chain = np.array([[[1.],[1.],[2.],[3.]], [[4.],[4.],[4.],[5.]]])
        values, weights = report.compress_balanced_chains(chain)
        np.testing.assert_array_equal(np.repeat(values,weights,axis=0),chain.reshape(-1,1))

    def test_burn_and_column_order_follow_recorded_chain_metadata(self):
        with tempfile.TemporaryDirectory() as folder:
            prefix = Path(folder)/'emulator'
            for i in range(1, 5):
                table = np.column_stack([np.ones(40)*2, np.zeros(40), np.arange(40)+i, np.arange(40)*10+i])
                np.savetxt(str(prefix)+f'.{i}.txt', table, header='weight minuslogpost second first')
            chains, values, weights, histories = report.read_chains(prefix, ['first', 'second'], burn=.5)
            self.assertEqual(chains.shape, (4,40,2))
            np.testing.assert_array_equal(chains[0,0], [201.,21.])
            np.testing.assert_array_equal(chains[0,1], chains[0,0])
            self.assertEqual(histories[0]['retained_rows'],20)
            self.assertEqual(int(weights.sum()),160)


@unittest.skipUnless(HAS_ARVIZ, 'Optional ArviZ dependency unavailable')
class DiagnosticTests(unittest.TestCase):
    def test_independent_chains_pass_and_separated_modes_fail(self):
        import arviz as az
        rng = np.random.default_rng(2897)
        chains = rng.normal(size=(4,6000,2))
        good = report.diagnose(chains, ['first','second'])
        self.assertTrue(good['diagnostics_passed'])
        self.assertLess(good['maximum_rank_rhat'],1.01)
        self.assertGreater(good['minimum_bulk_ess'],1000)
        self.assertEqual(good['tail_probabilities'], [.05, .95])
        # Tail ESS is the worse of the two specified quantile estimates,
        # independent of changing defaults in ArviZ's array interface.
        quantile_ess = [float(np.asarray(az.ess(chains[:, :, 0], method='quantile', prob=p)))
                        for p in (.05, .95)]
        self.assertAlmostEqual(good['parameters']['first']['tail_ess'], min(quantile_ess))
        chains[:,:,0] += np.arange(4)[:,None]*2
        bad = report.diagnose(chains,['first','second'])
        self.assertFalse(bad['diagnostics_passed'])
        self.assertGreater(bad['parameters']['first']['rank_rhat'],1.1)

    def test_slow_mixing_is_detected_after_rejection_expansion(self):
        rng = np.random.default_rng(2897)
        chain = np.repeat(rng.normal(size=(4,60,1)),100,axis=1)
        result = report.diagnose(chain,['parameter'])
        self.assertFalse(result['diagnostics_passed'])
        self.assertLess(result['minimum_bulk_ess'],1000)


if __name__ == '__main__':
    unittest.main()

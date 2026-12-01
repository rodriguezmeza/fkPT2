#!/usr/bin/env python3
"""Verify DESI release axes, covariance policy and both-model study routing."""
import copy
import contextlib
import importlib.util
import io
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
EXAMPLE = ROOT/'examples/symmetron_emulator_mcmc'
sys.path.insert(0, str(ROOT/'python'))
sys.path.insert(0, str(EXAMPLE))
import fkpt2_inference as inference
import prepare_desi as desi

spec = importlib.util.spec_from_file_location('symmetron_studies', EXAMPLE/'run.py')
studies = importlib.util.module_from_spec(spec)
spec.loader.exec_module(studies)
HAS_H5PY = importlib.util.find_spec('h5py') is not None


def release_fixture(path):
    import h5py
    k, p = np.array([.025, .075, .125, .175]), np.array([.001, .02, .1, .349])
    matrix = np.arange(8*12, dtype=float).reshape(8, 12)/100
    covariance = np.diag(np.arange(1., 9.))+.2
    with h5py.File(path, 'w') as f:
        f['name'] = 'gaussian_likelihood'
        for prefix in ('observable', 'covariance/observable', 'window/observable', 'window/theory'):
            f[prefix+'/labels_values'] = np.array(['spectrum'], dtype='S')
            spectrum = f.require_group(prefix+'/spectrum')
            theory = prefix == 'window/theory'
            spectrum['labels_values'] = np.array(['0', '2', '4'] if theory else ['0', '2'], dtype='S')
            spectrum.attrs['zeff'] = desi.RELEASE['samples']['desi-lrg1']['zeff']
            for ell in ((0, 2, 4) if theory else (0, 2)):
                spectrum[f'{ell}/k'] = p if theory else k
                spectrum[f'{ell}/value'] = 10*ell+np.arange(4.)
                spectrum[f'{ell}/norm'] = np.full(4, 100.)
                spectrum[f'{ell}/num_shotnoise'] = np.full(4, 10000.)
                spectrum[f'{ell}/k_edges'] = np.column_stack([k-.01, k+.01])
        f['window/value'] = matrix
        f['covariance/value'] = covariance
    return k, p, matrix, covariance


class ProfileTests(unittest.TestCase):
    def test_every_survey_uses_both_models_and_identical_prior_domains(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/'config.json'
            for survey in studies.SURVEYS:
                z = .57 if survey == 'cmass' else desi.RELEASE['samples'][survey]['zeff']
                fast = studies.profile(survey, 'fast', z)
                full = studies.profile(survey, 'full', z)
                self.assertEqual(fast['parameters'], full['parameters'])
                self.assertEqual(len(full['parameters']), 12)
                for config in (fast, full):
                    path.write_text(json.dumps(config))
                    inference.load_config(path)
                    self.assertEqual(config['solver']['zout'], z)
                    self.assertEqual(config['likelihood']['kind'], 'hartlap' if survey == 'cmass' else 'gaussian')
                    self.assertNotIn('h', config['class'])
                    fixed = studies.profile(survey, 'full', z, fixed_cosmology=True)
                    self.assertEqual(len(fixed['parameters']), 8)
                    self.assertIn('h', fixed['class'])

    def test_invalid_gravity_domains_seed_and_screening_are_rejected(self):
        config = studies.profile('cmass', 'full', .57)
        mutations = [lambda c:c['parameters']['m0'].update(min=0),
                     lambda c:c['parameters']['a_ssb'].update(max=1.1),
                     lambda c:c['parameters']['beta0'].update(min=-1),
                     lambda c:c['solver'].update(is_PS_input_LCDM=0),
                     lambda c:c['solver'].update(tauini=0),
                     lambda c:c['solver'].update(screening=0)]
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/'config.json'
            for mutate in mutations:
                changed = copy.deepcopy(config)
                mutate(changed)
                path.write_text(json.dumps(changed))
                with self.assertRaises(ValueError):
                    inference.load_config(path)

    def test_both_native_models_receive_gravity_and_cosmology_separately(self):
        for model in ('fast', 'full'):
            config = studies.profile('cmass', model, .57)
            direct = inference.DirectModel.__new__(inference.DirectModel)
            direct.config = config
            direct.parameter_names = tuple(config['parameters'])
            direct.targets = [p['target'] for p in config['parameters'].values()]
            direct.bounds = np.array([[p['min'],p['max']] for p in config['parameters'].values()])
            direct.cached_spectrum = None
            direct.class_grid = None
            direct.evaluations = 0
            direct.operator = SimpleNamespace(apply=lambda *args: np.zeros(4))
            seen = []
            def compute(cosmology, redshift, parameters):
                seen.append((cosmology, parameters))
                return SimpleNamespace(multipoles=np.ones((4, 4)))
            theta = [p['ref'] for p in config['parameters'].values()]
            theta[list(config['parameters']).index('m0')] = .21
            with patch.dict(sys.modules, {'fkpt2': SimpleNamespace(compute_from_class=compute)}):
                direct.predict(theta)
            cosmic, settings = seen[0]
            self.assertEqual(cosmic['h'], .676)
            self.assertEqual(settings['model'], studies.MODELS[model])
            self.assertIn('m0=0.20999999999999999', settings['modelOptions'])
            self.assertAlmostEqual(settings['bs2'], -4/7)
            self.assertNotIn('m0', settings)

    def test_mpi_sampling_requires_one_model_and_one_survey(self):
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            studies.main(['sample'])


@unittest.skipUnless(HAS_H5PY, 'DESI conversion requires optional h5py')
class DesiDataTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.source = Path(self.directory.name)/'release.h5'
        self.output = Path(self.directory.name)/'data.npz'
        self.k, self.p, self.matrix, self.covariance = release_fixture(self.source)

    def prepare(self):
        with patch.object(desi, 'verify'):
            return desi.prepare(self.source, self.output, 'desi-lrg1')

    def test_release_matrix_covariance_and_data_use_exact_same_selection(self):
        metadata = self.prepare()
        with np.load(self.output, allow_pickle=False) as f:
            rows = [0, 1, 2, 4, 5, 6]
            # Values must not be divided by norm or have shot noise removed again.
            np.testing.assert_array_equal(f['data'], [0, 1, 2, 20, 21, 22])
            np.testing.assert_array_equal(f['covariance'], self.covariance[np.ix_(rows,rows)])
            true = np.arange(12.).reshape(3,4)
            np.testing.assert_allclose(np.einsum('alkp,lp->ak', f['window'],true).ravel(),
                                       self.matrix[rows] @ true.ravel())
            np.testing.assert_array_equal(f['window_p'], self.p)
        self.assertTrue(metadata['covariance_pre_corrected'])
        before = self.output.read_bytes()
        self.prepare()
        self.assertEqual(before, self.output.read_bytes())

    def test_release_covariance_cannot_receive_a_second_hartlap_correction(self):
        metadata = self.prepare()
        config = studies.profile('desi-lrg1','full',metadata['redshift'])
        measured = inference.Measurement(self.output,config)
        residual = np.arange(6.)+1
        expected = -.5*residual @ np.linalg.solve(measured.covariance,residual)
        self.assertAlmostEqual(measured.logp(measured.data-residual), expected)
        config['likelihood']['kind'] = 'hartlap'
        with self.assertRaisesRegex(ValueError,'already includes'):
            inference.Measurement(self.output,config)

    def test_checksum_wrong_sample_and_axis_mismatch_fail(self):
        with self.assertRaisesRegex(ValueError,'checksum'):
            desi.prepare(self.source,self.output,'desi-lrg1')
        import h5py
        with h5py.File(self.source,'a') as f:
            f['covariance/observable/spectrum/2/k'][0] = .026
        with self.assertRaisesRegex(ValueError,'coordinates'):
            self.prepare()

    def test_joint_bao_input_is_rejected(self):
        import h5py
        with h5py.File(self.source,'a') as f:
            del f['observable/labels_values']
            f['observable/labels_values'] = np.array(['spectrum','baorecon'],dtype='S')
        with self.assertRaisesRegex(ValueError,'without a BAO'):
            self.prepare()


if __name__ == '__main__':
    unittest.main()

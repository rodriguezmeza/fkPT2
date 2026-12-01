#!/usr/bin/env python3
"""Check the observation basis, model routing, accuracy gate and Cobaya adapter."""
import copy
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

# The test suite is also run on NERSC login nodes, where Cray MPI cannot start.
os.environ['COBAYA_NOMPI'] = '1'

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'python'))
import fkpt2_inference as inference
from fkpt2_observation import flat_lcdm_background

spec = importlib.util.spec_from_file_location('perlmutter_workflow', ROOT/'hpc/perlmutter/workflow.py')
workflow = importlib.util.module_from_spec(spec)
spec.loader.exec_module(workflow)

HAS_SCIPY = importlib.util.find_spec('scipy') is not None
HAS_COBAYA = importlib.util.find_spec('cobaya') is not None


def configuration():
    config = inference.load_config(ROOT/'hpc/perlmutter/examples/symmetron.json')
    config['parameters'] = {'beta0': dict(target='symmetron.beta0', min=0., max=1., ref=.5, proposal=.1)}
    return config


def power_bundle(path, config):
    cosmology = config['class']
    geometry = flat_lcdm_background(cosmology, .57)
    metadata = dict(statistic='pk', measurement_type='survey', ordering='multipole_major', redshift=.57,
                    covariance_mocks=100, window_convention='release_discrete_matrix', power_unit='(Mpc/h_fid)^3',
                    fiducial_geometry=geometry, fiducial_class=cosmology)
    p = np.array([.05, .1])
    matrix = np.zeros((2, 3, 2, 2))
    matrix[0, 0] = np.eye(2)
    matrix[1, 1] = np.eye(2)
    np.savez(path, k=p, ells=[0, 2], data=[1., 2., 3., 4.], covariance=np.diag([2., 3., 4., 5.]),
             window_p=p, window=matrix, metadata=json.dumps(metadata))


@unittest.skipUnless(HAS_SCIPY, 'Fourier projection requires optional SciPy')
class PowerObservationTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.path = Path(self.directory.name)/'data.npz'
        self.config = configuration()
        power_bundle(self.path, self.config)
        self.measurement = inference.Measurement(self.path, self.config)
        self.operator = inference.PowerObservation(self.config, self.measurement)
        self.k = np.geomspace(.001, 1., 100)
        self.multipoles = np.array([2+3*self.k, 5-2*self.k, np.zeros(100)])

    def test_identity_ap_and_discrete_window_preserve_multipole_order(self):
        result = self.operator.apply(self.k, self.multipoles, self.config['class'])
        np.testing.assert_allclose(result, [2.15, 2.3, 4.9, 4.8], rtol=1e-12)

    def test_isotropic_dilation_has_inverse_volume_and_inverse_k(self):
        q = 1.2
        self.operator.fiducial = dict(self.operator.fiducial)
        self.operator.fiducial['H'] *= q
        self.operator.fiducial['D_M'] /= q
        result = self.operator.apply(self.k, self.multipoles, self.config['class'])
        p = self.measurement.p/q
        np.testing.assert_allclose(result, np.r_[2+3*p, 5-2*p]/q**3, rtol=1e-12)

    def test_window_includes_hexadecapole_leakage_without_extra_dp(self):
        self.measurement.window[0, 2] = np.eye(2)*7
        self.multipoles[2] = 11
        result = self.operator.apply(self.k, self.multipoles, self.config['class'])
        np.testing.assert_allclose(result, [79.15, 79.3, 4.9, 4.8], rtol=1e-12)

    def test_window_support_cannot_extrapolate(self):
        with self.assertRaisesRegex(ValueError, 'entire AP-remapped'):
            self.operator.apply(self.k[:20], self.multipoles[:, :20], self.config['class'])

    def test_hartlap_and_sellentin_heavens_use_the_same_covariance_basis(self):
        prediction = np.array([0., 1., 2., 3.])
        chi2 = sum(1/np.array([2., 3., 4., 5.]))
        self.assertAlmostEqual(self.measurement.logp(prediction), -.5*(100-4-2)/(100-1)*chi2)
        self.config['likelihood']['kind'] = 'sellentin_heavens'
        measurement = inference.Measurement(self.path, self.config)
        self.assertAlmostEqual(measurement.logp(prediction), -50*np.log1p(chi2/99))


class RoutingAndGateTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.output = Path(self.directory.name)
        self.data = self.output/'data.npz'
        self.config = configuration()
        power_bundle(self.data, self.config)
        self.config_path = self.output/'config.json'
        self.config_path.write_text(json.dumps(self.config))
        self.fake_code = dict(fkpt2='binary-one', classy='classy-one', inference='source-one')
        self.fingerprint = patch.object(inference, 'solver_fingerprint', return_value=self.fake_code)
        self.fingerprint.start()
        self.addCleanup(self.fingerprint.stop)

    def install_fake_model(self):
        path = self.output/'model.fkem'
        path.write_bytes(b'fake native model for gate test')
        inference.atomic_json(self.output/'validation.json', dict(passed=True, identity=inference.identity(self.config, self.data),
                                                                 model_sha256=inference.sha256(path), limits=self.config['validation']))
        model = SimpleNamespace(parameter_names=('beta0',), predict=lambda t: np.array([1., 2., 3., 4.]))
        return SimpleNamespace(Emulator=lambda path: model)

    def test_emulator_likelihood_does_not_construct_or_run_the_direct_solver(self):
        native = self.install_fake_model()
        with patch.dict(sys.modules, {'fkpt2': native}), patch.object(inference, 'DirectModel', side_effect=AssertionError('Direct solver called')):
            model = inference.InferenceModel(self.config_path, self.data, self.output)
            self.assertEqual(model.logp({'beta0': .5}), 0.)

    def test_gate_rejects_failed_stale_and_modified_artifacts(self):
        for change in ('failed', 'data', 'config', 'binary', 'model', 'limits'):
            with self.subTest(change=change):
                power_bundle(self.data, self.config)
                self.config_path.write_text(json.dumps(self.config))
                self.fake_code['fkpt2'] = 'binary-one'
                native = self.install_fake_model()
                report_path = self.output/'validation.json'
                if change == 'failed':
                    report = json.loads(report_path.read_text())
                    report['passed'] = False
                    inference.atomic_json(report_path, report)
                elif change == 'data':
                    with self.data.open('ab') as stream:
                        stream.write(b'changed')
                elif change == 'config':
                    changed = copy.deepcopy(self.config)
                    changed['model_options']['m0'] = .2
                    self.config_path.write_text(json.dumps(changed))
                elif change == 'binary':
                    self.fake_code['fkpt2'] = 'binary-two'
                elif change == 'limits':
                    changed = copy.deepcopy(self.config)
                    changed['validation']['max_emulator_chi2'] = .01
                    self.config_path.write_text(json.dumps(changed))
                else:
                    (self.output/'model.fkem').write_bytes(b'changed weights')
                with patch.dict(sys.modules, {'fkpt2': native}), self.assertRaisesRegex(ValueError, 'gate'):
                    inference.InferenceModel(self.config_path, self.data, self.output)

    def test_symmetron_options_route_through_model_options_and_coevolution(self):
        seen = []
        # Bypass expensive constructor, but exercise the real routing method.
        direct = inference.DirectModel.__new__(inference.DirectModel)
        direct.config = self.config
        direct.parameter_names = ('beta0',)
        direct.bounds = np.array([[0., 1.]])
        direct.targets = ['symmetron.beta0']
        direct.evaluations = 0
        direct.config['solver']['b1'] = 2.
        direct.cached_spectrum = (np.arange(10.), np.ones(10), dict(h=.676, Om=.31, zout=.57))
        direct.operator = SimpleNamespace(apply=lambda k, multipoles, cosmology: multipoles.ravel())
        def compute(k, pk, parameters):
            seen.append(parameters)
            return SimpleNamespace(multipoles=np.array([[.1, 1., 2., 3.]]))
        with patch.dict(sys.modules, {'fkpt2': SimpleNamespace(compute=compute)}):
            direct.predict([.7])
        self.assertIn('beta0=0.69999999999999996', seen[0]['modelOptions'])
        self.assertNotIn('symmetron.beta0', seen[0])
        self.assertAlmostEqual(seen[0]['bs2'], -4/7)
        self.assertAlmostEqual(seen[0]['b3nl'], 32/315)
        self.assertEqual(direct.evaluations, 1)

    def test_portable_weights_require_new_validation_after_binary_change(self):
        before = inference.identity(self.config, self.data)
        self.fake_code['fkpt2'] = 'binary-two'
        after = inference.identity(self.config, self.data)
        # identity snapshots must not share mutable test dictionaries.
        before['code'] = dict(before['code'], fkpt2='binary-one')
        self.assertNotEqual(before, after)
        self.assertEqual(inference.portable_identity(before), inference.portable_identity(after))

    def test_generation_resumes_without_recomputing_completed_targets(self):
        calls = []
        def predict(theta):
            calls.append(theta.copy())
            return np.arange(4.)+theta[0]
        direct = SimpleNamespace(predict=predict)
        with patch.object(inference, 'DirectModel', return_value=direct):
            inference.generate(self.config, self.data, self.output, samples=12)
            self.assertEqual(len(calls), 12)
            calls.clear()
            inference.generate(self.config, self.data, self.output, samples=12)
            self.assertEqual(calls, [])
            with self.assertRaisesRegex(ValueError, 'Existing dataset differs'):
                inference.generate(self.config, self.data, self.output, samples=13)

    def test_sampling_and_network_tuning_preserve_exact_targets_but_not_changed_priors(self):
        before = inference.identity(self.config, self.data)
        self.config['mcmc']['Rminus1_stop'] = .005
        self.config['training']['layers'] = [256, 256]
        self.config['parameters']['beta0']['proposal'] = .02
        self.assertEqual(before, inference.identity(self.config, self.data))
        self.config['parameters']['beta0']['max'] = 2.
        self.assertNotEqual(before, inference.identity(self.config, self.data))

    def test_resume_preserves_target_and_does_not_overwrite_existing_chains(self):
        self.install_fake_model()
        workflow.record_run(self.config, self.data, self.output, 'emulator', False, 12)
        (self.output/'chains').mkdir()
        (self.output/'chains/emulator.1.txt').write_text('saved chain')
        self.config['mcmc']['max_samples'] = 1000
        workflow.record_run(self.config, self.data, self.output, 'emulator', True, 1000)
        with self.assertRaisesRegex(ValueError, 'output exists'):
            workflow.record_run(self.config, self.data, self.output, 'emulator', False, 1000)
        changed = copy.deepcopy(self.config)
        changed['model_options']['m0'] = .2
        with self.assertRaisesRegex(ValueError, 'Cannot resume'):
            workflow.record_run(changed, self.data, self.output, 'emulator', True, 1000)
        (self.output/'model.fkem').write_bytes(b'different weights')
        with self.assertRaisesRegex(ValueError, 'Cannot resume'):
            workflow.record_run(self.config, self.data, self.output, 'emulator', True, 1000)
        (self.output/'run-emulator.json').unlink()
        with self.assertRaisesRegex(ValueError, 'without their verified'):
            workflow.record_run(self.config, self.data, self.output, 'emulator', True, 1000)

    def test_validation_checks_actual_likelihood_bias_and_invalidates_a_crashed_rerun(self):
        measurement = inference.Measurement(self.data, self.config)
        truth = measurement.data+100
        direct = SimpleNamespace(measurement=measurement, predict=lambda theta: truth)
        self.config['validation']['samples'] = 4
        self.config_path.write_text(json.dumps(self.config))
        np.savez(self.output/'dataset.npz', X=inference.latin_hypercube(self.config, 12, 1))
        model = SimpleNamespace(metadata={'identity': copy.deepcopy(inference.identity(self.config, self.data))},
                                predict=lambda points: np.tile(truth, (len(points), 1)))
        native = SimpleNamespace(Emulator=lambda path: model)
        (self.output/'model.fkem').write_bytes(b'weights')
        with patch.dict(sys.modules, {'fkpt2': native}), patch.object(inference, 'DirectModel', return_value=direct):
            report = inference.validate(self.config, self.data, self.output)
            self.assertTrue(report['passed'])
            # Tiny prediction error can still bias log L for a poor-fitting model.
            model.predict = lambda points: np.tile(truth+.1, (len(points), 1))
            report = inference.validate(self.config, self.data, self.output)
            self.assertLess(report['max_emulator_chi2'], self.config['validation']['max_emulator_chi2'])
            self.assertGreater(report['max_abs_delta_loglike'], self.config['validation']['max_abs_delta_loglike'])
            self.assertFalse(report['passed'])
            model.metadata['identity']['data_sha256'] = 'different measurement'
            with self.assertRaisesRegex(ValueError, 'stale'):
                inference.validate(self.config, self.data, self.output)
            self.assertFalse(json.loads((self.output/'validation.json').read_text())['passed'])

    @unittest.skipUnless(HAS_COBAYA, 'Cobaya optional dependency unavailable')
    def test_cobaya_discovers_dynamic_inputs_and_evaluates_native_likelihood(self):
        from cobaya.model import get_model
        native = self.install_fake_model()
        info = inference.cobaya_info(self.config_path, self.data, self.output, self.output/'chain')
        info.pop('sampler')
        info.pop('output')
        with patch.dict(sys.modules, {'fkpt2': native}):
            with get_model(info) as model:
                np.testing.assert_allclose(model.loglikes({'beta0': .4})[0], [0.])


class ConfigurationTests(unittest.TestCase):
    def test_both_examples_are_measured_data_and_use_compatible_observables(self):
        for name in ('gsm', 'symmetron'):
            config = inference.load_config(ROOT/f'hpc/perlmutter/examples/{name}.json')
            self.assertGreaterEqual(config['validation']['samples'], 32)
            self.assertLessEqual(config['validation']['max_emulator_chi2'], .1)
            points = inference.latin_hypercube(config, 31, 345)
            self.assertEqual(points.shape, (31, len(config['parameters'])))
        config = configuration()
        config['solver']['gsm'] = True
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/'invalid.json'
            path.write_text(json.dumps(config))
            with self.assertRaisesRegex(ValueError, 'does not support'):
                inference.load_config(path)

    def test_shell_entrypoints_parse(self):
        for path in (ROOT/'hpc/perlmutter').iterdir():
            if path.suffix in ('.sh', '.sbatch'):
                subprocess.run(['bash', '-n', str(path)], check=True)


if __name__ == '__main__':
    unittest.main()

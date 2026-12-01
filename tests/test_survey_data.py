#!/usr/bin/env python3
"""Measured-data contracts, covariance likelihoods and non-mock reporting."""
import copy
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT/'python'))
from fkpt2_observation import ObservedLikelihood, SurveyObservation, HybridModel
from fkpt2_survey_data import SurveyData, likelihood_policy, validate_covariance


def module(name):
    spec = importlib.util.spec_from_file_location(name, PROJECT/f'examples/gsm_emulator_mcmc/{name}.py')
    loaded = importlib.util.module_from_spec(spec); spec.loader.exec_module(loaded)
    return loaded


class SurveyTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.path = Path(self.directory.name)/'survey.npz'
        self.config = json.loads((PROJECT/'examples/gsm_emulator_mcmc/survey.json').read_text())
        self.config['observation_operator']['window'] = {'kind':'identity'}
        self.operator = SurveyObservation(self.config['design'], self.config['observation_operator'])
        self.metadata = dict(label='Synthetic validation fixture; not BOSS', source='unit test',
            redshift=.5, fiducial_class=self.config['observation_operator']['ap']['fiducial_class'],
            statistic='xi', ordering='multipole_major', separation_unit='Mpc/h_fid',
            estimator='angular-cell Landy-Szalay', window_convention='ls_angular_corrected',
            measurement_type='validation_fixture', covariance_mocks=1000)

    def save(self, **changes):
        arrays = dict(s=self.operator.s, bin_edges=self.operator.edges, ells=self.operator.ells,
            data=np.arange(self.operator.output_size, dtype=float), covariance=np.eye(self.operator.output_size),
            metadata=json.dumps(self.metadata))
        arrays.update(changes)
        np.savez(self.path, **arrays)
        return SurveyData({'path':self.path, 'likelihood':{'kind':'hartlap','mocks':1000}})

    def test_loads_full_covariance_without_second_window_convolution(self):
        c = np.eye(self.operator.output_size)
        c[0, 1] = c[1, 0] = .3
        survey = self.save(covariance=c)
        survey.validate_operator(self.operator)
        np.testing.assert_array_equal(survey.covariance, c)
        self.assertEqual(survey.describe()['data_size'], self.operator.output_size)
        self.assertEqual(len(survey.sha256),64)

    def test_s2xi_conversion_transforms_both_covariance_axes(self):
        scale = np.tile(self.operator.s**2, len(self.operator.ells))
        self.metadata['statistic'] = 's2xi'
        raw = np.eye(len(scale))+.1
        survey = self.save(data=scale, covariance=raw*scale[:, None]*scale[None, :])
        np.testing.assert_allclose(survey.data, 1)
        np.testing.assert_allclose(survey.covariance, raw)

    def test_rejects_ambiguous_order_units_and_mock_count(self):
        for key, value in [('ordering','interleaved'),('separation_unit','Mpc'),('covariance_mocks',997)]:
            old = self.metadata[key]; self.metadata[key] = value
            with self.assertRaises(ValueError): self.save()
            self.metadata[key] = old

    def test_rejects_wrong_geometry_bins_and_duplicate_window(self):
        survey = self.save()
        for change in ['redshift','fiducial','edges','window']:
            specification = copy.deepcopy(self.config['observation_operator'])
            design = copy.deepcopy(self.config['design'])
            if change == 'redshift': design['fixed']['zout'] = .6
            if change == 'fiducial': specification['ap']['fiducial_class']['h'] += .01
            if change == 'edges': specification['bin_edges'][0] += .1
            if change == 'window': specification['window'] = self.config['observation_operator']['window'] | {'kind':'gaussian_selection','radius_perp':160,'radius_parallel':100}
            with self.assertRaises(ValueError): survey.validate_operator(SurveyObservation(design, specification))

    def test_measured_matrix_requires_matching_checksum(self):
        filename = self.path.parent/'window.npz'
        np.savez(filename, s=self.operator.s, ells=self.operator.ells, matrix=np.eye(self.operator.output_size))
        specification = copy.deepcopy(self.config['observation_operator'])
        specification['window'] = {'kind':'matrix','path':str(filename)}
        o = SurveyObservation(self.config['design'], specification)
        self.metadata.update(window_convention='matrix', window_sha256=o.window_file_hash)
        self.save().validate_operator(o)
        self.metadata['window_sha256'] = '0'*64
        with self.assertRaisesRegex(ValueError, 'checksum'): self.save().validate_operator(o)

    def test_covariance_rejects_asymmetry_nonfinite_and_singular_inputs(self):
        for c in [np.array([[1.,.2],[0,1]]),np.ones((2,2)),np.diag([1.,np.nan]),np.eye(3)]:
            with self.assertRaises(ValueError): validate_covariance(c,2)
        for n in [3,4,True,1000.5]:
            with self.assertRaises(ValueError): likelihood_policy({'kind':'hartlap','mocks':n},2)

    def test_likelihoods_and_priors_match_independent_formulas(self):
        model = SimpleNamespace(bounds=np.array([[-2,2],[.5,3.]]), parameter_names=('x','y'), predict=lambda t: np.asarray(t))
        covariance = np.array([[2.,.4],[.4,1.]])
        data, theta = np.array([.1,1.]), np.array([.5,2.])
        residual = data-theta
        chi2 = residual @ np.linalg.inv(covariance) @ residual
        prior = -.5*(theta[0]/.3)**2-np.log(theta[1])
        priors = {'x':{'kind':'gaussian','mean':0,'sigma':.3},'y':{'kind':'log_uniform'}}
        for kind, expected in [('gaussian',-.5*chi2),('hartlap',-.5*(100-2-2)/99*chi2),
                               ('sellentin_heavens',-50*np.log1p(chi2/99))]:
            likelihood = ObservedLikelihood(model,data,covariance,{'kind':kind,'mocks':100},priors)
            self.assertAlmostEqual(likelihood(theta),expected+prior,places=13)
            self.assertEqual(likelihood([10,2]),-np.inf)

    def test_pack_refuses_unmatched_public_boss_array_dimensions(self):
        packer = module('pack_survey')
        with self.assertRaisesRegex(ValueError,'bases differ'):
            packer.pack(np.zeros((202,3)),np.eye(48),np.arange(203),[0,2],self.metadata,self.path,{'kind':'gaussian'})
        self.assertFalse(self.path.exists())

    def test_reports_constraints_without_invented_truth(self):
        runner = module('run')
        draws = np.random.default_rng(582).normal(size=(4,100,2))
        summary = runner.summarize(draws,20,['a','b'])
        for entry in summary.values():
            self.assertIsNone(entry['truth'])
            self.assertIsNone(entry['truth_in_68_percent_interval'])
        json.dumps(summary,allow_nan=False)

    def test_release_supplied_geometry_is_used_verbatim(self):
        geometry = {'h':.676,'H':91.,'D_M':2100.}
        self.metadata['fiducial_geometry'] = geometry
        specification = copy.deepcopy(self.config['observation_operator'])
        specification['ap']['fiducial_geometry'] = geometry
        operator = SurveyObservation(self.config['design'],specification)
        self.save().validate_operator(operator)
        self.assertEqual(operator.fiducial,geometry)
        # The release's approximate Omega_m label does not replace H and D.
        self.assertNotEqual(operator.fiducial['H'],self.operator.fiducial['H'])

    def test_hybrid_keeps_broad_prior_and_counts_exact_fallback(self):
        class Direct:
            s, ells = np.array([40.]), (0,)
            evaluations = 0
            def predict(self, theta):
                self.evaluations += 1
                return np.array([3*theta[0]])
        direct = Direct()
        emulator = SimpleNamespace(bounds=np.array([[.2,.8]]),parameter_names=('x',),predict=lambda x:2*np.asarray(x))
        hybrid = HybridModel(emulator,direct,[[0.,1.]])
        np.testing.assert_array_equal(hybrid.predict([.5]),[1.])
        np.testing.assert_array_equal(hybrid.predict([.9]),[2.7])
        self.assertEqual(hybrid.evaluations,1)
        likelihood = ObservedLikelihood(hybrid,[0],[[1]])
        self.assertEqual(likelihood([-1]),-np.inf)
        self.assertEqual(hybrid.evaluations,1)
        hybrid = HybridModel(emulator,direct,[[0.,1.]],{'center':[.5],'precision':[[100]],'radius':1})
        np.testing.assert_allclose(hybrid.predict([.7]),[2.1],atol=1e-14)
        self.assertEqual(hybrid.evaluations,2)

    def test_targeted_design_is_reproducible_and_preserves_declared_bounds(self):
        from fkpt2_emulator import generate_dataset
        spectrum = self.path.parent/'spectrum.txt'
        np.savetxt(spectrum,[[.1,1],[1,1]])
        config = {'parameters':{'clpt_b1':[0.,2.]},'spectrum':str(spectrum),'s_range':[30.,40.], 'ns':2,'ells':[0],
                  'sampling':{'kind':'gaussian_unit','center':[.5],'covariance':[[.01]],'log_indices':[]}}
        def compute(k,pk,parameters):
            s=np.linspace(parameters['smin'],parameters['smax'],parameters['Ns'])
            return SimpleNamespace(gsm=np.column_stack([s,np.full((2,3),parameters['clpt_b1'])]))
        stub=SimpleNamespace(__file__=__file__,available_addons=lambda:[],compute=compute)
        with patch.dict(sys.modules,{'fkpt2':stub}):
            generate_dataset(config,self.path,samples=16,seed=35)
            with np.load(self.path) as d: first=d['X'].copy();metadata=json.loads(str(d['metadata']))
            generate_dataset(config,self.path,samples=16,seed=35)
        with np.load(self.path) as d: np.testing.assert_array_equal(d['X'],first)
        self.assertTrue(np.all((first>=0)&(first<=2)))
        self.assertEqual(metadata['design'],'bounded_gaussian_in_unit_coordinates')

    def test_public_cmass_import_uses_the_same_indices_on_both_covariance_axes(self):
        try: import h5py
        except ImportError: self.skipTest('h5py is needed only for the public-container importer')
        prepare = module('prepare_cmass')
        filename = self.path.parent/'public.h5'
        covariance = np.diag(np.arange(1,22,dtype=float))+.01
        with h5py.File(filename,'w') as f:
            g=f.create_group('cmass_ngc');cf=g.create_group('bCf')
            cf['x']=np.arange(7.5,40,5);cf['cov']=covariance;cf['binsize']=5;cf['nsims']=2048
            cf['l0']=np.arange(7.);cf['l2']=10+np.arange(7.);cf['l4']=20+np.arange(7.)
            g['z/eff']=.57;g['fid/H']=1.37;g['fid/D']=.31
        with patch.object(prepare,'verify',return_value=b'validated synthetic input'):
            audit=prepare.prepare(filename,self.path,minimum=10,maximum=30)
        indices=[1,2,3,4,8,9,10,11]
        with np.load(self.path) as d:
            np.testing.assert_array_equal(d['covariance'],covariance[np.ix_(indices,indices)])
            np.testing.assert_array_equal(d['data'],[1,2,3,4,11,12,13,14])
            np.testing.assert_array_equal(d['bin_edges'],[10,15,20,25,30])
        self.assertEqual(audit['metadata']['source_covariance_indices'],indices)


if __name__ == '__main__': unittest.main()

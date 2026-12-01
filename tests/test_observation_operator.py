#!/usr/bin/env python3
"""Independent geometry, AP, pair-window and binning checks; optional CLASS probe."""
import argparse
import copy
import json
from pathlib import Path
import shlex
import subprocess
import sys
import tempfile
import unittest

import numpy as np

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT/'python'))
from fkpt2_observation import SurveyObservation, flat_lcdm_background, legendre

CLASS_DIR = None
CC = 'cc'
CLASS_LIBS = '-lc++' if sys.platform == 'darwin' else '-lstdc++'


def fixture():
    return json.loads((PROJECT/'examples/gsm_emulator_mcmc/survey.json').read_text())


class ObservationTests(unittest.TestCase):
    def test_identity_ap_and_exact_volume_bin_average(self):
        c = fixture()
        c['observation_operator']['window'] = {'kind': 'identity'}
        c['observation_operator']['ap']['fiducial_class'] = dict(c['design']['class'], h=.67, omega_cdm=.12)
        o = SurveyObservation(c['design'], c['observation_operator'])
        theta = list(c['truth'].values())
        np.testing.assert_allclose(o.ap_scales(theta), [1, 1], atol=1e-15)
        raw = np.concatenate([a+b*o.raw_s for a, b in [(1., .1), (.5, -.02), (-.2, .003)]])
        average_s = .75*(o.edges[1:]**4-o.edges[:-1]**4)/(o.edges[1:]**3-o.edges[:-1]**3)
        expected = np.concatenate([a+b*average_s for a, b in [(1., .1), (.5, -.02), (-.2, .003)]])
        np.testing.assert_allclose(o.apply(raw, theta), expected, atol=2e-13)

    def test_h_units_cancel_at_fixed_density_fractions(self):
        c = fixture()
        d = c['design']
        d['class'] = {'Omega_b': .05, 'Omega_cdm': .25, 'Omega_g': 5e-5, 'N_ur': 3.046}
        d['parameters'] = {'class.h': [.6, .8]}
        c['observation_operator']['ap']['fiducial_class'] = dict(d['class'], h=.7)
        o = SurveyObservation(d, c['observation_operator'])
        for h in (.6, .7, .8):
            np.testing.assert_allclose(o.ap_scales([h]), [1, 1], rtol=1e-14)

    def test_rr_multipole_coupling_matches_analytic_legendre_products(self):
        c = fixture()
        c['observation_operator']['ap']['enabled'] = False
        with tempfile.TemporaryDirectory() as directory:
            filename = Path(directory)/'rr.npz'
            np.savez(filename, s=[0, 150], ells=[0, 2], Q=[[1, .2], [1, .2]])
            c['observation_operator']['window'] = {'kind': 'rr_multipoles', 'path': str(filename)}
            o = SurveyObservation(c['design'], c['observation_operator'])
            raw = np.repeat([2., .6, -.2], len(o.raw_s))
            expected = [2+.6*.2/5, 2*.2+.6*(1+2*.2/7)-.2*2*.2/7,
                        -.2+.6*18*.2/35-.2*20*.2/77]
            np.testing.assert_allclose(o.apply(raw, list(c['truth'].values())).reshape(3, -1),
                                       np.repeat(np.array(expected)[:, None], len(o.s), axis=1), atol=1e-13)

    def test_joint_ap_window_and_audit_matrix(self):
        c = fixture()
        o = SurveyObservation(c['design'], c['observation_operator'])
        theta = list(c['truth'].values())
        raw = np.random.default_rng(391).normal(size=len(o.raw_s)*3)
        np.testing.assert_allclose(o.apply(raw, theta), o.matrix(theta) @ raw, atol=3e-15)
        # Independent high-order quadrature for radial-independent multipoles.
        raw = np.repeat([1., .4, -.1], len(o.raw_s))
        refined = copy.deepcopy(c['observation_operator'])
        refined.update(angular_points=256, radial_points=24)
        r = SurveyObservation(c['design'], refined)
        np.testing.assert_allclose(o.apply(raw, theta), r.apply(raw, theta), atol=5e-13)

    def test_isotropic_pair_normalization_and_global_mask_convention(self):
        c = fixture()
        c['observation_operator']['ap']['enabled'] = False
        c['observation_operator']['window'].update(radius_perp=120, radius_parallel=120)
        o = SurveyObservation(c['design'], c['observation_operator'])
        theta = list(c['truth'].values())
        raw = np.repeat([1., .2, -.1], len(o.raw_s))
        np.testing.assert_allclose(o.apply(raw, theta).reshape(3, -1), np.repeat([[1.], [.2], [-.1]], len(o.s), axis=1), atol=1e-13)
        c['observation_operator']['window']['normalization'] = 'global'
        g = SurveyObservation(c['design'], c['observation_operator'])
        self.assertTrue(np.all(g.apply(raw, theta)[:len(o.s)] < 1))

    def test_precomputed_matrix_preserves_declared_layout(self):
        c = fixture()
        c['observation_operator']['window'] = {'kind': 'identity'}
        base = SurveyObservation(c['design'], c['observation_operator'])
        with tempfile.TemporaryDirectory() as directory:
            filename = Path(directory)/'matrix.npz'
            window = np.eye(base.output_size)
            window[len(base.s), 0] = -.3
            np.savez(filename, matrix=window, s=base.s, ells=base.ells)
            c['observation_operator']['window'] = {'kind': 'matrix', 'path': str(filename)}
            o = SurveyObservation(c['design'], c['observation_operator'])
            raw = np.random.default_rng(1).normal(size=len(o.raw_s)*3)
            theta = list(c['truth'].values())
            np.testing.assert_allclose(o.apply(raw, theta), window @ base.apply(raw, theta), atol=1e-15)
            np.testing.assert_allclose(o.matrix(theta), window @ base.matrix(theta), atol=1e-15)

    def test_domain_and_background_rejection(self):
        c = fixture()
        c['design'].update(s_range=[40, 110], ns=29)
        with self.assertRaisesRegex(ValueError, 'widen the training grid'):
            SurveyObservation(c['design'], c['observation_operator'])
        c = fixture()
        for change in ({'N_ncdm': 1}, {'Omega_k': .01}, {'omega_b': -.1}, {'T_cmb': -1}):
            with self.assertRaises(ValueError):
                flat_lcdm_background(dict(c['design']['class'], h=.67, omega_cdm=.12, **change), .5)

    def test_fast_background_against_class(self):
        if CLASS_DIR is None:
            self.skipTest('Set --class-dir for independent CLASS background validation')
        with tempfile.TemporaryDirectory() as directory:
            directory = Path(directory)
            executable = directory/'geometry'
            command = [*shlex.split(CC), '-std=gnu17', '-I'+str(CLASS_DIR/'include'),
                '-I'+str(CLASS_DIR/'external/HyRec2020'), '-I'+str(CLASS_DIR/'external/RecfastCLASS'),
                '-I'+str(CLASS_DIR/'external/heating'), str(PROJECT/'tests/fixtures/emulator/class_geometry_probe.c'),
                str(CLASS_DIR/'libclass.a'), *shlex.split(CLASS_LIBS), '-lm', '-o', str(executable)]
            subprocess.run(command, check=True, capture_output=True, text=True)
            cases = [dict(fixture()['design']['class'], h=h, omega_cdm=omega)
                     for h, omega in ((.65,.112), (.65,.128), (.69,.112), (.69,.128), (.67,.12), (.685,.115))]
            cases += [dict(fixture()['design']['class'], h=h, omega_cdm=omega,
                           N_ncdm=1, omega_ncdm=.00064, N_ur=2.0328)
                      for h, omega in ((.55,.08), (.91,.16), (.676,.119))]
            cases += [dict(fixture()['design']['class'], h=.676, omega_cdm=.119,
                           N_ncdm=1, m_ncdm=.06, N_ur=2.0328)]
            for cosmology in cases:
                ini = directory/'geometry.ini'
                ini.write_text(''.join(f'{k} = {v}\n' for k,v in cosmology.items())+
                               'tol_background_integration = 1e-12\n')
                for redshift in (.38, .5, .61):
                    process = subprocess.run([str(executable), str(ini), str(redshift)], check=True, capture_output=True, text=True)
                    values = np.fromstring(process.stdout, sep=' ')
                    fast = flat_lcdm_background(cosmology, redshift)
                    np.testing.assert_allclose(values, [fast['h'], fast['H'], fast['D_M']], rtol=2e-7)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--class-dir', type=Path)
    parser.add_argument('--cc', default=CC)
    parser.add_argument('--class-libs', default=CLASS_LIBS)
    args, rest = parser.parse_known_args()
    CLASS_DIR = args.class_dir.resolve() if args.class_dir else None
    CC, CLASS_LIBS = args.cc, args.class_libs
    unittest.main(argv=[__file__, *rest])

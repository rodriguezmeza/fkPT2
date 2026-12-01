"""Validated configuration-space survey measurements and covariance policies.

NPZ bundles use a multipole-major data vector, s, bin_edges, ells, covariance,
and a scalar JSON metadata string. No pickle, inferred bins or mock fallback.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np


def validate_covariance(covariance, size):
    covariance = np.asarray(covariance, dtype=float)
    if covariance.shape != (size, size) or not np.all(np.isfinite(covariance)):
        raise ValueError('Covariance must be finite and square in the declared data basis')
    if not np.allclose(covariance, covariance.T, rtol=1e-10, atol=1e-14*np.max(np.abs(covariance))):
        raise ValueError('Covariance is not symmetric; no automatic symmetrization is applied')
    try:
        np.linalg.cholesky(covariance)
    except np.linalg.LinAlgError as error:
        raise ValueError('Covariance must be positive definite') from error
    return covariance


def likelihood_policy(specification, size):
    specification = dict(specification or {'kind': 'gaussian'})
    kind = specification.get('kind')
    if kind not in ('gaussian', 'hartlap', 'sellentin_heavens'):
        raise ValueError('Likelihood kind must be gaussian, hartlap or sellentin_heavens')
    scale = 1.
    mocks = specification.get('mocks')
    if kind != 'gaussian':
        if not isinstance(mocks, int) or isinstance(mocks, bool) or mocks <= size+2:
            raise ValueError('Finite-mock covariance policies require integer mocks > data size + 2')
        if kind == 'hartlap':
            scale = (mocks-size-2)/(mocks-1)
    return dict(specification, precision_scale=scale, data_size=size)


def gaussian_log_prior(theta, names, priors):
    result = 0.
    for name, specification in (priors or {}).items():
        if name not in names:
            raise ValueError(f'Prior refers to an unfitted parameter: {name}')
        value = theta[names.index(name)]
        if specification['kind'] == 'gaussian':
            mean, sigma = float(specification['mean']), float(specification['sigma'])
            if not np.isfinite(mean) or not np.isfinite(sigma) or sigma <= 0:
                raise ValueError('Gaussian prior needs a finite mean and positive sigma')
            result -= .5*((value-mean)/sigma)**2
        elif specification['kind'] == 'log_uniform':
            if value <= 0:
                return -np.inf
            result -= np.log(value)
        else:
            raise ValueError('Additional priors must be gaussian or log_uniform')
    return float(result)


class SurveyData:
    """Load one matched, already selected measurement/covariance bundle."""
    def __init__(self, specification):
        self.path = Path(specification['path']).resolve()
        with np.load(self.path, allow_pickle=False) as bundle:
            self.s = np.asarray(bundle['s'], dtype=float)
            self.edges = np.asarray(bundle['bin_edges'], dtype=float)
            self.ells = tuple(int(e) for e in bundle['ells'])
            self.data = np.asarray(bundle['data'], dtype=float)
            self.covariance = np.asarray(bundle['covariance'], dtype=float)
            self.metadata = json.loads(str(bundle['metadata'].item()))
        m = self.metadata
        for key in ('label', 'source', 'redshift', 'fiducial_class', 'statistic', 'ordering',
                    'separation_unit', 'estimator', 'window_convention', 'measurement_type'):
            if key not in m:
                raise ValueError(f'Survey metadata is missing {key}')
        if m['measurement_type'] not in ('survey', 'validation_fixture'):
            raise ValueError('Declare survey or validation_fixture measurement_type')
        if not m['label'] or not m['source']:
            raise ValueError('Survey label and source are required')
        if m['ordering'] != 'multipole_major' or m['separation_unit'] != 'Mpc/h_fid':
            raise ValueError('Bundle requires multipole_major ordering and Mpc/h_fid units')
        if (self.s.ndim != 1 or len(self.s) < 1 or self.edges.shape != (len(self.s)+1,) or
            not np.all(np.isfinite(self.edges)) or np.any(np.diff(self.edges) <= 0) or self.edges[0] <= 0 or
            not np.all(np.isfinite(self.s)) or np.any(self.s <= self.edges[:-1]) or np.any(self.s >= self.edges[1:])):
            raise ValueError('Explicit positive bin edges and centers inside each bin are required')
        if not self.ells or len(set(self.ells)) != len(self.ells) or any(e not in (0,2,4,6,8) for e in self.ells):
            raise ValueError('Invalid observed multipole orders')
        if self.data.shape != (len(self.s)*len(self.ells),) or not np.all(np.isfinite(self.data)):
            raise ValueError('Survey data vector differs from the declared bin/multipole basis')
        validate_covariance(self.covariance, len(self.data))
        if m['statistic'] == 's2xi':
            scale = np.tile(self.s**2, len(self.ells))
            self.data = self.data/scale
            self.covariance = self.covariance/scale[:, None]/scale[None, :]
        elif m['statistic'] != 'xi':
            raise ValueError('Statistic must be xi or s2xi')
        if 'likelihood' not in specification:
            raise ValueError('Choose an explicit survey likelihood/covariance policy')
        self.likelihood = likelihood_policy(specification['likelihood'], len(self.data))
        if (self.likelihood['kind'] != 'gaussian' and
            m.get('covariance_mocks', self.likelihood['mocks']) != self.likelihood['mocks']):
            raise ValueError('Likelihood mock count differs from the measurement covariance metadata')
        self.sha256 = hashlib.sha256(self.path.read_bytes()).hexdigest()

    def validate_operator(self, operator):
        from fkpt2_observation import fiducial_background
        m = self.metadata
        if self.ells != operator.ells or self.edges.shape != operator.edges.shape or not np.allclose(self.edges, operator.edges, atol=1e-10, rtol=0):
            raise ValueError('Survey bins/multipoles do not match the observation operator')
        if not np.isclose(float(m['redshift']), operator.z, atol=1e-10, rtol=0):
            raise ValueError('Survey effective redshift differs from the model')
        if not operator.ap_enabled:
            raise ValueError('Survey fits require explicit AP geometry')
        fiducial = fiducial_background(m, operator.z, operator.distance_points)
        for key in ('h', 'H', 'D_M'):
            if not np.isclose(fiducial[key], operator.fiducial[key], rtol=1e-10):
                raise ValueError('Survey and operator fiducial cosmologies differ')
        convention = m['window_convention']
        if convention == 'ls_angular_corrected':
            if operator.window_kind != 'identity':
                raise ValueError('Angular-cell Landy-Szalay multipoles already remove the pair window; applying it again double-counts the mask')
        elif convention == 'matrix':
            if operator.window_kind != 'matrix':
                raise ValueError('This measurement requires its calibrated window matrix')
        elif convention in ('pair_monopole', 'global'):
            if operator.window_kind != 'rr_multipoles' or operator.normalization != convention:
                raise ValueError('Measurement requires matching measured RR multipoles and normalization')
        else:
            raise ValueError('Unknown survey window/estimator convention')
        if m.get('window_sha256') and m['window_sha256'] != operator.window_file_hash:
            raise ValueError('Measured window checksum differs from the data metadata')

    def describe(self):
        return {'path': str(self.path), 'sha256': self.sha256, 'metadata': self.metadata,
                'likelihood': self.likelihood, 'covariance_condition_number': float(np.linalg.cond(self.covariance)),
                'data_size': len(self.data), 'covariance_space': 'observed xi multipoles; no second convolution'}

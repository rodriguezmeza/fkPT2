"""AP remapping, random-pair survey windows, and radial bin averaging.

This module operates on correlation functions, not Fourier-space power.
Coordinates are Mpc/h_model before remapping and Mpc/h_fid in the data.
The reference implementation uses flat LambdaCDM geometry, with photons,
massless species and optionally one standard thermal massive neutrino species.
Radiation and Fermi-Dirac integrals use CLASS constants.
"""
from __future__ import annotations

import copy
import hashlib
import itertools
import json
from functools import lru_cache
from pathlib import Path

import numpy as np


def legendre(ell, x):
    return np.polynomial.legendre.legval(x, [0.]*ell+[1.])


def flat_lcdm_background(cosmology, z, nodes=64):
    """Return H(z) [km/s/Mpc], comoving D_M [Mpc], and density fractions.

    Friedmann background for the supported CLASS models, evaluated by
    Gauss-Legendre quadrature. This is not a fitted distance emulator and does
    not rerun CLASS perturbations. Unsupported background sectors are rejected.
    """
    for key in ('Omega_k', 'Omega_fld', 'Omega_scf', 'Omega_dcdmdr', 'Omega_idm',
                'N_idr'):
        if key in cosmology and np.any(np.asarray(cosmology[key], dtype=float) != 0):
            raise ValueError(f'Fast AP geometry does not support nonzero {key}')
    if 'N_eff' in cosmology or 'Omega_ur' in cosmology or 'omega_ur' in cosmology:
        raise ValueError('Fast AP geometry requires relativistic species specified with N_ur')
    if any(k in cosmology for k in ('w0_fld', 'wa_fld', 'Omega_dr', 'omega_dcdmdr', 'Gamma_dcdm')):
        raise ValueError('Fast AP geometry supports a flat LambdaCDM background only')
    h = float(cosmology.get('h', float(cosmology.get('H0', 67.))/100))
    if h <= 0 or not np.isfinite(h) or z <= 0 or not np.isfinite(z):
        raise ValueError('AP geometry requires finite h > 0 and z > 0')
    matter = 0.
    for species in ('b', 'cdm'):
        physical, fractional = 'omega_'+species, 'Omega_'+species
        if physical in cosmology and fractional in cosmology:
            raise ValueError(f'Specify only one of {physical} and {fractional}')
        if physical not in cosmology and fractional not in cosmology:
            raise ValueError(f'AP geometry requires an explicit {physical} or {fractional}')
        density = float(cosmology[physical])/h**2 if physical in cosmology else float(cosmology[fractional])
        if density < 0 or not np.isfinite(density):
            raise ValueError('Matter densities must be finite and nonnegative')
        matter += density
    if sum(k in cosmology for k in ('T_cmb', 'omega_g', 'Omega_g')) > 1:
        raise ValueError('Specify only one photon density or temperature')
    if 'Omega_g' in cosmology:
        photons = float(cosmology['Omega_g'])
    elif 'omega_g' in cosmology:
        photons = float(cosmology['omega_g'])/h**2
    else:
        # CLASS include/physical_constants.h and input.c: black-body density.
        c, gravity, k_b, planck, mpc = 2.99792458e8, 6.67428e-11, 1.3806504e-23, 6.62606896e-34, 3.085677581282e22
        temperature = float(cosmology.get('T_cmb', 2.7255))
        if temperature <= 0 or not np.isfinite(temperature):
            raise ValueError('Photon temperature must be positive and finite')
        sigma = 2*np.pi**5*k_b**4/(15*planck**3*c**2)
        photons = (4*sigma/c*temperature**4)/(3*c*c*1.e10*h*h/(mpc*mpc)/(8*np.pi*gravity))
    nur = float(cosmology.get('N_ur', 3.044))
    if photons < 0 or nur < 0 or not np.all(np.isfinite([photons, nur])):
        raise ValueError('Radiation densities must be finite and nonnegative')
    radiation = photons*(1+nur*7/8*(4/11)**(4/3))
    neutrino = _thermal_neutrino(cosmology, photons, h)
    neutrino_today = float(neutrino(np.array([0.]))[0])
    vacuum = 1-matter-radiation-neutrino_today
    if (not np.all(np.isfinite([matter, radiation, vacuum])) or matter <= 0 or radiation < 0 or vacuum < 0):
        raise ValueError('Invalid flat LambdaCDM density fractions')
    if 'Omega_Lambda' in cosmology and not np.isclose(float(cosmology['Omega_Lambda']), vacuum, atol=1e-9, rtol=0):
        raise ValueError('Omega_Lambda is inconsistent with flat closure')
    x, weights = _distance_nodes(int(nodes))
    zs = z*(x+1)/2
    e = np.sqrt(matter*(1+zs)**3+radiation*(1+zs)**4+neutrino(zs)+vacuum)
    distance = 299792.458/(100*h)*z/2*np.dot(weights, 1/e)
    hubble = 100*h*np.sqrt(matter*(1+z)**3+radiation*(1+z)**4+float(neutrino(np.array([z]))[0])+vacuum)
    return {'h': h, 'H': float(hubble), 'D_M': float(distance),
            'Omega_m': matter+neutrino_today, 'Omega_r': radiation, 'Omega_Lambda': vacuum}


@lru_cache(maxsize=1)
def _fermi_nodes():
    q, w = np.polynomial.laguerre.laggauss(64)
    return q, w*q*q/(1+np.exp(-q))


def _fermi_energy(mass_over_temperature):
    q, w = _fermi_nodes()
    return np.sqrt(q*q+np.asarray(mass_over_temperature)[..., None]**2) @ w


@lru_cache(maxsize=128)
def _mass_from_density(ratio, temperature):
    prefactor = 15/np.pi**4*temperature**4
    if ratio < prefactor*_fermi_energy(0.):
        raise ValueError('Thermal neutrino density is below the massless limit')
    low, high = 0., max(1., ratio/prefactor)
    for _ in range(60):
        middle = (low+high)/2
        if prefactor*_fermi_energy(middle) < ratio: low = middle
        else: high = middle
    return (low+high)/2


def _thermal_neutrino(cosmology, photons, h):
    count = float(cosmology.get('N_ncdm', 0))
    if count == 0:
        if any(float(cosmology.get(k, 0)) != 0 for k in ('m_ncdm', 'omega_ncdm', 'Omega_ncdm')):
            raise ValueError('Specify N_ncdm=1 for one thermal massive species')
        return lambda z: np.zeros_like(z)
    if count != 1 or any(k in cosmology for k in ('use_ncdm_psd_files', 'ncdm_psd_filenames', 'ncdm_psd_parameters')):
        raise ValueError('Fast AP geometry supports one standard thermal massive species')
    if float(cosmology.get('ksi_ncdm', 0)) != 0 or float(cosmology.get('deg_ncdm', 1)) != 1:
        raise ValueError('Fast AP geometry requires zero neutrino chemical potential and unit degeneracy')
    temperature = float(cosmology.get('T_ncdm', .71611))
    if not np.isfinite(temperature) or temperature <= 0 or any(k in cosmology for k in ('omega_g', 'Omega_g')):
        raise ValueError('Massive-species geometry needs positive T_ncdm and photon temperature T_cmb')
    supplied = [k for k in ('m_ncdm', 'omega_ncdm', 'Omega_ncdm') if k in cosmology]
    if len(supplied) != 1:
        raise ValueError('Supply exactly one massive-species mass or density')
    prefactor = photons*15/np.pi**4*temperature**4
    if supplied[0] == 'm_ncdm':
        mass = float(cosmology['m_ncdm'])
        if mass < 0 or not np.isfinite(mass): raise ValueError('Neutrino mass must be nonnegative and finite')
        y = mass*1.602176487e-19/(1.3806504e-23*float(cosmology.get('T_cmb', 2.7255))*temperature)
    else:
        density = float(cosmology[supplied[0]])/(h*h if supplied[0] == 'omega_ncdm' else 1.)
        if not np.isfinite(density) or density <= 0: raise ValueError('Neutrino density must be positive and finite')
        y = _mass_from_density(round(density/photons, 12), temperature)
    return lambda z: prefactor*(1+z)**4*_fermi_energy(y/(1+z))


@lru_cache(maxsize=16)
def _distance_nodes(nodes):
    if nodes < 8:
        raise ValueError('Use at least eight distance quadrature nodes')
    return np.polynomial.legendre.leggauss(nodes)


def fiducial_background(specification, z, nodes=64):
    """Use release-supplied physical distances verbatim when provided."""
    if 'fiducial_geometry' not in specification:
        return flat_lcdm_background(specification['fiducial_class'], z, nodes)
    values = dict(specification['fiducial_geometry'])
    if any(k not in values or not np.isfinite(float(values[k])) or float(values[k]) <= 0
           for k in ('h', 'H', 'D_M')):
        raise ValueError('Published fiducial geometry requires positive finite h, H [km/s/Mpc], D_M [Mpc]')
    return {key: float(values[key]) for key in ('h', 'H', 'D_M')}


class SurveyObservation:
    """One immutable observation operator shared by mock, direct and emulator.

    Raw multipoles are reconstructed at AP-remapped (s', mu'), multiplied by
    Q(s_fid, mu_fid), projected and averaged with s_fid^2 ds. AP-induced higher
    angular orders are retained in the joint quadrature. Both forward models
    have the same intrinsic truncation to their supplied true multipoles.
    """
    def __init__(self, design, specification):
        self.design = copy.deepcopy(design)
        self.specification = copy.deepcopy(specification)
        self.names = tuple(design['parameters'])
        self.bounds = np.asarray(list(design['parameters'].values()), dtype=float)
        self.raw_s = np.linspace(*design['s_range'], design['ns'])
        if len(self.raw_s) < 2 or self.raw_s[0] <= 0 or np.any(np.diff(self.raw_s) <= 0):
            raise ValueError('Observation operators need at least two positive, increasing raw separations')
        self.raw_ells = tuple(design['ells'])
        self.ells = tuple(specification.get('ells', self.raw_ells))
        if any(e not in (0, 2, 4, 6, 8) for e in self.ells) or len(set(self.ells)) != len(self.ells):
            raise ValueError('Observed multipoles must be distinct even orders up to eight')
        self.edges = np.asarray(specification['bin_edges'], dtype=float)
        if self.edges.ndim != 1 or len(self.edges) < 2 or not np.all(np.isfinite(self.edges)) or self.edges[0] <= 0 or np.any(np.diff(self.edges) <= 0):
            raise ValueError('Bin edges must be finite, positive and strictly increasing')
        self.s = (self.edges[1:]+self.edges[:-1])/2
        self.output_size = len(self.s)*len(self.ells)
        self.angular_points = int(specification.get('angular_points', 64))
        self.radial_points = int(specification.get('radial_points', 4))
        if self.angular_points < 16 or self.radial_points < 1:
            raise ValueError('Require >=16 angular nodes and >=1 radial node')
        self.mu, self.mu_weight = np.polynomial.legendre.leggauss(self.angular_points)
        x, w = np.polynomial.legendre.leggauss(self.radial_points)
        half = np.diff(self.edges)/2
        self.radius = self.s[:, None]+half[:, None]*x
        self.radial_weight = half[:, None]*w*self.radius**2
        self.project = np.array([(2*e+1)/2*self.mu_weight*legendre(e, self.mu) for e in self.ells])
        ap = specification.get('ap', {})
        self.ap_enabled = bool(ap.get('enabled', True))
        self.z = float(design['fixed'].get('zout', .5))
        self.distance_points = int(ap.get('distance_points', 64))
        if self.ap_enabled:
            if 'class' not in design:
                raise ValueError('AP geometry requires a CLASS cosmology in the design')
            self.fiducial_class = dict(ap['fiducial_class'])
            self.fiducial = fiducial_background(ap, self.z, self.distance_points)
        else:
            self.fiducial_class, self.fiducial = {}, None
        self.window_spec = specification.get('window', {'kind': 'identity'})
        self.window_kind = self.window_spec.get('kind', 'identity')
        self.external_matrix = None
        self.window_file_hash = None
        q = self._window(self.radius, self.mu)
        if not np.all(np.isfinite(q)) or np.min(q) < -1e-10:
            raise ValueError('The supplied pair window is nonfinite or negative')
        q = np.maximum(q, 0)
        self.q = q
        self.q0 = np.sum(q*self.mu_weight, axis=-1)/2
        self.normalization = self.window_spec.get('normalization', 'pair_monopole')
        if self.normalization not in ('pair_monopole', 'global'):
            raise ValueError('Window normalization must be pair_monopole or global')
        self.kernel = self._kernel(q, self.normalization)
        self.identity_kernel = self._kernel(np.ones_like(q), 'global')
        if self.window_kind == 'matrix':
            filename = Path(self.window_spec['path'])
            with np.load(filename, allow_pickle=False) as data:
                matrix = np.asarray(data['matrix'], dtype=float)
                if 's' not in data or not np.allclose(data['s'], self.s, rtol=0, atol=1e-10):
                    raise ValueError('Window matrix s must match the observed bin centers')
                if 'ells' not in data or tuple(data['ells']) != self.ells:
                    raise ValueError('Window matrix multipole order differs from the data')
            if matrix.shape != (self.output_size, self.output_size) or not np.all(np.isfinite(matrix)):
                raise ValueError('Window matrix must be finite and square in multipole-major bin order')
            self.external_matrix = matrix
            self.window_file_hash = hashlib.sha256(filename.read_bytes()).hexdigest()
        self._validate_coverage()

    def _window(self, radius, mu):
        shape = radius.shape+(len(mu),)
        if self.window_kind in ('identity', 'matrix'):
            return np.ones(shape)
        if self.window_kind == 'gaussian_selection':
            transverse = float(self.window_spec['radius_perp'])
            parallel = float(self.window_spec['radius_parallel'])
            if min(transverse, parallel) <= 0 or not np.all(np.isfinite([transverse, parallel])):
                raise ValueError('Selection radii must be positive and finite')
            return np.exp(-radius[..., None]**2/4*((1-mu**2)/transverse**2+mu**2/parallel**2))
        if self.window_kind == 'rr_multipoles':
            filename = Path(self.window_spec['path'])
            with np.load(filename, allow_pickle=False) as data:
                s, ells, multipoles = np.asarray(data['s']), tuple(data['ells']), np.asarray(data['Q'])
            if (s.ndim != 1 or len(s) < 2 or np.any(np.diff(s) <= 0) or not np.all(np.isfinite(s)) or
                not ells or ells[0] != 0 or len(set(ells)) != len(ells) or any(e < 0 or e > 16 or e % 2 for e in ells) or
                multipoles.shape != (len(s), len(ells)) or not np.all(np.isfinite(multipoles)) or np.any(multipoles[:, 0] <= 0)):
                raise ValueError('Invalid random-pair multipole file')
            if s[0] > self.edges[0] or s[-1] < self.edges[-1]:
                raise ValueError('Random-pair window does not cover the observed bin edges')
            q = np.zeros(shape)
            for j, ell in enumerate(ells):
                q += np.interp(radius, s, multipoles[:, j])[..., None]*legendre(ell, mu)
            self.window_file_hash = hashlib.sha256(filename.read_bytes()).hexdigest()
            return q
        raise ValueError(f'Unknown survey window kind {self.window_kind}')

    def _kernel(self, q, normalization):
        q0 = np.sum(q*self.mu_weight, axis=-1)/2
        denominator = np.sum(self.radial_weight*(q0 if normalization == 'pair_monopole' else 1), axis=1)
        if np.any(denominator <= 0):
            raise ValueError('Survey window has a nonpositive radial-bin normalization')
        return (self.project[:, None, None, :]*q[None, ...]*self.radial_weight[None, ..., None]
                /denominator[None, :, None, None])

    def cosmology(self, theta):
        result = dict(self.design.get('class', {}))
        for name, value in zip(self.names, theta):
            if name.startswith('class.'):
                result[name[6:]] = float(value)
        return result

    def ap_scales(self, theta):
        if not self.ap_enabled:
            return 1., 1.
        actual = flat_lcdm_background(self.cosmology(theta), self.z, self.distance_points)
        # Multiplying the physical distance ratios by h_model/h_fid is
        # essential: source and observed separations use different h units.
        factor = actual['h']/self.fiducial['h']
        return factor*self.fiducial['H']/actual['H'], factor*actual['D_M']/self.fiducial['D_M']

    def _validate_coverage(self):
        if len(self.names) > 12:
            raise ValueError('Coverage audit supports at most twelve varying parameters')
        extrema = []
        for corner in itertools.product(*self.bounds):
            scales = self.ap_scales(corner)
            extrema.extend(scales)
        limits = [self.edges[0]*min(extrema), self.edges[-1]*max(extrema)]
        if limits[0] < self.raw_s[0] or limits[1] > self.raw_s[-1]:
            raise ValueError(f'AP domain needs raw separations {limits}; widen the training grid')
        self.required_true_range = limits

    def _coordinates(self, theta, ap):
        qpar, qperp = self.ap_scales(theta) if ap else (1., 1.)
        stretch = np.sqrt(qpar*qpar*self.mu**2+qperp*qperp*(1-self.mu**2))
        radius = self.radius[..., None]*stretch
        if radius.min() < self.raw_s[0] or radius.max() > self.raw_s[-1]:
            raise ValueError('AP remapping exceeds the model grid; extrapolation is forbidden')
        return radius, qpar*self.mu/stretch

    def apply(self, raw, theta, *, ap=True, window=True):
        raw = np.asarray(raw, dtype=float)
        if raw.shape != (len(self.raw_ells)*len(self.raw_s),) or not np.all(np.isfinite(raw)):
            raise ValueError('Raw GSM prediction has an invalid shape or values')
        radius, mu = self._coordinates(theta, ap and self.ap_enabled)
        xi = np.zeros_like(radius)
        for ell, values in zip(self.raw_ells, raw.reshape(len(self.raw_ells), -1)):
            xi += np.interp(radius, self.raw_s, values)*legendre(ell, mu)
        kernel = self.kernel if window else self.identity_kernel
        projected = np.einsum('lbra,bra->lb', kernel, xi, optimize=False).ravel()
        if window and self.external_matrix is not None:
            projected = self.external_matrix @ projected
        return projected

    def matrix(self, theta, *, ap=True, window=True):
        """Explicit linear observation matrix at a fixed cosmology, for auditing."""
        radius, mu = self._coordinates(theta, ap and self.ap_enabled)
        left = np.clip(np.searchsorted(self.raw_s, radius, side='right')-1, 0, len(self.raw_s)-2)
        fraction = (radius-self.raw_s[left])/(self.raw_s[left+1]-self.raw_s[left])
        matrix = np.zeros((self.output_size, len(self.raw_s)*len(self.raw_ells)))
        kernel = self.kernel if window else self.identity_kernel
        for i in range(len(self.ells)):
            for b in range(len(self.s)):
                for j, ell in enumerate(self.raw_ells):
                    weights = kernel[i, b]*legendre(ell, mu)
                    column = (np.bincount(left[b].ravel(), (weights*(1-fraction[b])).ravel(), minlength=len(self.raw_s))+
                              np.bincount((left[b]+1).ravel(), (weights*fraction[b]).ravel(), minlength=len(self.raw_s)))
                    matrix[i*len(self.s)+b, j*len(self.raw_s):(j+1)*len(self.raw_s)] = column
        return self.external_matrix @ matrix if window and self.external_matrix is not None else matrix

    def describe(self):
        return {'specification': self.specification, 'units': 'observed Mpc/h_fid; raw Mpc/h_model',
                'window_kind': self.window_kind, 'window_file_sha256': self.window_file_hash,
                'normalization': self.normalization, 'fiducial_background': self.fiducial,
                'required_true_range': self.required_true_range, 'observed_ells': self.ells,
                'true_ells': self.raw_ells, 'bin_edges': self.edges.tolist(),
                'angular_points': self.angular_points, 'radial_points': self.radial_points,
                'background': 'flat LambdaCDM including radiation and optional one thermal massive species',
                'ap_higher_angular_orders': 'retained in the joint AP/window quadrature',
                'synthetic_window': self.window_kind == 'gaussian_selection',
                'integral_constraint': 'only if encoded in an externally supplied window matrix'}

    def save(self, filename, theta, point_kind='truth'):
        matrix = {f'matrix_at_{point_kind}': self.matrix(theta)}
        np.savez_compressed(filename, raw_s=self.raw_s, raw_ells=self.raw_ells, s=self.s,
                            ells=self.ells, edges=self.edges, radius=self.radius, mu=self.mu,
                            pair_window=self.q, kernel=self.kernel, **matrix,
                            specification=json.dumps(self.describe(), allow_nan=False))


class ObservedModel:
    """Wrap either native GSM or a C emulator with exactly the same operator."""
    def __init__(self, raw_model, operator):
        self.raw_model, self.operator = raw_model, operator
        self.bounds = raw_model.bounds
        self.parameter_names = operator.names
        self.s, self.ells, self.output_size = operator.s, operator.ells, operator.output_size

    def predict(self, theta):
        return self.operator.apply(self.raw_model.predict(theta), theta)

    @property
    def evaluations(self):
        return int(getattr(self.raw_model, 'evaluations', 0))


class HybridModel:
    """Validated local surrogate with exact direct fallback, under wider priors."""
    def __init__(self, emulator, direct, bounds, trust_region=None):
        self.emulator, self.direct = emulator, direct
        self.bounds = np.asarray(bounds, dtype=float)
        self.parameter_names = emulator.parameter_names
        self.emulator_bounds = np.asarray(emulator.bounds)
        self.s, self.ells = direct.s, direct.ells
        self.trust_region = trust_region
        if self.bounds.shape != self.emulator_bounds.shape or np.any(self.bounds[:,0] > self.emulator_bounds[:,0]) or np.any(self.bounds[:,1] < self.emulator_bounds[:,1]):
            raise ValueError('The inference prior must contain the complete surrogate domain')

    @property
    def evaluations(self):
        return self.direct.evaluations

    def predict(self, theta):
        theta = np.asarray(theta)
        inside = np.all(theta >= self.emulator_bounds[:,0]) and np.all(theta <= self.emulator_bounds[:,1])
        if inside and self.trust_region is not None:
            region = self.trust_region
            coordinates = theta.copy(); coordinate_bounds = self.bounds.copy()
            for j in region.get('log_indices', []):
                if theta[j] <= 0: inside = False; break
                coordinates[j] = np.log(theta[j]); coordinate_bounds[j] = np.log(coordinate_bounds[j])
            if inside:
                unit = (coordinates-coordinate_bounds[:,0])/np.diff(coordinate_bounds,axis=1)[:,0]
                difference = unit-np.asarray(region['center'])
                inside = float(difference @ np.asarray(region['precision']) @ difference) <= region['radius']**2
        return self.emulator.predict(theta) if inside else self.direct.predict(theta)


class ObservedLikelihood:
    def __init__(self, model, data, covariance, likelihood=None, priors=None):
        from fkpt2_survey_data import validate_covariance, likelihood_policy, gaussian_log_prior
        self.model = model
        self.data = np.array(data, dtype=float, copy=True)
        covariance = validate_covariance(covariance, len(data))
        self.policy = likelihood_policy(likelihood, len(data))
        self.priors = priors or {}
        gaussian_log_prior(model.bounds.mean(axis=1), list(model.parameter_names), self.priors)
        self.whitener = np.linalg.solve(np.linalg.cholesky(covariance), np.eye(len(data)))

    @property
    def evaluations(self):
        return int(getattr(self.model, 'evaluations', 0))

    def __call__(self, theta):
        theta = np.asarray(theta, dtype=float)
        if (theta.shape != (len(self.model.bounds),) or not np.all(np.isfinite(theta)) or
            np.any(theta < self.model.bounds[:, 0]) or np.any(theta > self.model.bounds[:, 1])):
            return -np.inf
        residual = self.whitener @ (self.data-self.model.predict(theta))
        chi2 = float(residual @ residual)
        if self.policy['kind'] == 'sellentin_heavens':
            mocks = self.policy['mocks']
            logp = -.5*mocks*np.log1p(chi2/(mocks-1))
        else:
            logp = -.5*self.policy['precision_scale']*chi2
        from fkpt2_survey_data import gaussian_log_prior
        return float(logp+gaussian_log_prior(theta, list(self.model.parameter_names), self.priors))

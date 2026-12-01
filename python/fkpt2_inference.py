"""Survey-aware offline training and resident-emulator inference for Cobaya.

GSM predicts xi; both Symmetron addons predict P(k). Both are converted to
the measured data basis *before* training. No observational effects run twice.
The module has no import-time Cobaya, CLASS, h5py or native solver dependency.
"""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import hashlib
import importlib
import json
import multiprocessing
import os
from pathlib import Path
import tempfile
import time

import numpy as np

from fkpt2_survey_data import SurveyData, likelihood_policy, validate_covariance


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024*1024), b''):
            digest.update(block)
    return digest.hexdigest()


def canonical_hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode='w', dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write('\n')
    os.replace(temporary, path)


def load_config(path):
    path = Path(path).resolve()
    config = json.loads(path.read_text())
    if config['observable'] not in ('gsm', 'symmetron_pk'):
        raise ValueError('Choose observable=gsm or symmetron_pk')
    names = list(config['parameters'])
    bounds = np.array([[p['min'], p['max']] for p in config['parameters'].values()], float)
    if not names or bounds.shape != (len(names), 2) or not np.isfinite(bounds).all() or np.any(bounds[:, 1] <= bounds[:, 0]):
        raise ValueError('Parameters require finite nonempty bounds')
    targets = [p['target'] for p in config['parameters'].values()]
    if len(set(targets)) != len(targets) or any(not n.isidentifier() for n in names):
        raise ValueError('Use unique solver targets and simple Cobaya parameter names')
    gsm = {'clpt_b1', 'clpt_b2', 'clpt_bs2', 'clpt_b01', 'c1eft', 'c2eft', 's2eft'}
    pk = {'b1', 'b2', 'bs2', 'b3nl', 'alpha0', 'alpha2', 'alpha4', 'ctilde', 'pshotp', 'alpha0shot', 'alpha2shot',
          'symmetron.beta0', 'symmetron.m0', 'symmetron.a_ssb'}
    cosmology = {'class.h', 'class.omega_b', 'class.omega_cdm', 'class.A_s', 'class.n_s', 'class.Omega_b', 'class.Omega_cdm'}
    if any(t not in (gsm if config['observable'] == 'gsm' else pk) | cosmology for t in targets):
        raise ValueError('Unsupported parameter target for this observable')
    for p in config['parameters'].values():
        if not p['min'] <= p['ref'] <= p['max'] or not 0 < p['proposal'] < p['max']-p['min']:
            raise ValueError('References must lie in the prior; proposals must be positive and narrower than it')
    if config.get('likelihood', {}).get('kind') not in ('hartlap', 'gaussian', 'sellentin_heavens'):
        raise ValueError('Declare an explicit covariance likelihood policy')
    expected_models = ('lcdm',) if config['observable'] == 'gsm' else ('symmetron', 'symmetronfull')
    if config['solver']['model'].lower() not in expected_models:
        raise ValueError('GSM requires LCDM; power requires Symmetron or SymmetronFull')
    if config['observable'] == 'symmetron_pk' and any(config['solver'].get(k) for k in ('gsm', 'clpt')):
        raise ValueError('Symmetron power inference does not support GSM/CLPT')
    if config['observable'] == 'symmetron_pk':
        for option in ('beta0', 'm0', 'a_ssb'):
            parameter = next((p for p in config['parameters'].values() if p['target'] == 'symmetron.'+option), None)
            low, high = ((parameter['min'], parameter['max']) if parameter else
                         (config['model_options'][option],)*2)
            if (not np.isfinite([low, high]).all() or (option == 'beta0' and low < 0)
                    or (option == 'm0' and low <= 0) or (option == 'a_ssb' and not 0 < low <= high <= 1)):
                raise ValueError('Symmetron requires beta0 >= 0, m0 > 0 and 0 < a_ssb <= 1')
            if option == 'a_ssb' and config['solver'].get('tauini', -4.) >= np.log(low):
                raise ValueError('Start the growth integration before the earliest allowed symmetry breaking')
        if config['solver'].get('is_PS_input_LCDM', 1) != 1:
            raise ValueError('CLASS supplies a GR seed: Symmetron inference requires is_PS_input_LCDM=1')
        if config['solver']['model'].lower() == 'symmetronfull' and config['solver'].get('screening', 1) != 1:
            raise ValueError('Physical SymmetronFull inference requires screening=1')
    if 'spectrum_grid' in config:
        grid = config['spectrum_grid']
        if (set(grid) != {'kmin', 'kmax', 'samples'}
                or not isinstance(grid['samples'], int) or grid['samples'] < 10
                or not np.isfinite([grid['kmin'], grid['kmax']]).all()
                or not 0 < grid['kmin'] < grid['kmax']):
            raise ValueError('Declare a finite increasing fixed CLASS spectrum grid with >=10 samples')
    # Return the portable specification unchanged: paths are supplied separately.
    return config


def design(config):
    return dict(parameters={p['target']: [p['min'], p['max']] for p in config['parameters'].values()},
                **{'class': config['class']}, fixed=config['solver'], **config.get('grid', {}))


class Measurement:
    """Read a prepared, checksum-audited survey xi or P(k) bundle."""
    def __init__(self, path, config):
        self.path = Path(path).resolve()
        self.sha256 = sha256(self.path)
        with np.load(self.path, allow_pickle=False) as bundle:
            self.metadata = json.loads(str(bundle['metadata'].item()))
            self.x = np.array(bundle['s'] if config['observable'] == 'gsm' else bundle['k'])
            self.ells = tuple(int(e) for e in bundle['ells'])
            self.data = np.array(bundle['data'], float)
            self.covariance = validate_covariance(bundle['covariance'], len(self.data))
            if config['observable'] == 'symmetron_pk':
                self.p = np.array(bundle['window_p'], float)
                self.window = np.array(bundle['window'], float)
        if (self.data.shape != (len(self.ells)*len(self.x),) or not np.isfinite(self.data).all()
                or self.x.ndim != 1 or not np.isfinite(self.x).all() or np.any(self.x <= 0)
                or np.any(np.diff(self.x) <= 0) or self.ells != (0, 2)):
            raise ValueError('Invalid measured monopole/quadrupole basis')
        expected = 'xi' if config['observable'] == 'gsm' else 'pk'
        if (self.metadata.get('statistic') != expected or self.metadata.get('measurement_type') != 'survey'
                or self.metadata.get('ordering') != 'multipole_major'
                or not np.isclose(config['solver']['zout'], self.metadata['redshift'], rtol=0, atol=1e-10)):
            raise ValueError('Measurement statistic, provenance, ordering or redshift mismatch')
        policy = dict(config['likelihood'])
        mocks = self.metadata['covariance_mocks']
        if policy.get('mocks', mocks) != mocks:
            raise ValueError('Covariance mock count differs from the release')
        if policy['kind'] != 'gaussian':
            policy['mocks'] = mocks
        self.policy = likelihood_policy(policy, len(self.data))
        if self.metadata.get('covariance_pre_corrected') and self.policy['kind'] != 'gaussian':
            raise ValueError('Release covariance already includes corrections; use gaussian without another mock correction')
        self.whitener = np.linalg.solve(np.linalg.cholesky(self.covariance), np.eye(len(self.data)))
        if config['observable'] == 'gsm':
            self.survey = SurveyData({'path': str(self.path), 'likelihood': policy})
        elif (self.window.shape != (2, 3, len(self.x), len(self.p)) or not np.isfinite(self.window).all()
              or self.p.ndim != 1 or not np.isfinite(self.p).all() or np.any(self.p <= 0) or np.any(np.diff(self.p) <= 0)
              or self.metadata.get('window_convention') != 'release_discrete_matrix'
              or self.metadata.get('power_unit') != '(Mpc/h_fid)^3'):
            raise ValueError('Invalid release window matrix or Fourier units')

    def logp(self, prediction):
        prediction = np.asarray(prediction)
        if prediction.shape != self.data.shape or not np.isfinite(prediction).all():
            raise ValueError('Nonfinite prediction or wrong data basis')
        residual = self.whitener @ (self.data-prediction)
        chi2 = float(residual @ residual)
        if self.policy['kind'] == 'sellentin_heavens':
            return float(-.5*self.policy['mocks']*np.log1p(chi2/(self.policy['mocks']-1)))
        return -.5*self.policy['precision_scale']*chi2


class PowerObservation:
    """Fourier AP remapping followed by the supplied, already integrated mask.

The release stores W[a,l,k,p], including p quadrature weights. Its discrete
contraction follows PyBird Projection.integrWindow; multiplying by dp again
would be incorrect. All three true multipoles contribute to observed P0/P2.
"""
    def __init__(self, config, measurement):
        from fkpt2_observation import fiducial_background
        self.config, self.measurement = config, measurement
        self.fiducial = fiducial_background(measurement.metadata, config['solver']['zout'])
        self.mu, weight = np.polynomial.legendre.leggauss(config.get('angular_points', 64))
        self.project = np.array([(2*ell+1)/2*weight*np.polynomial.legendre.Legendre.basis(ell)(self.mu)
                                 for ell in (0, 2, 4)])

    def apply(self, k, multipoles, cosmology):
        from scipy.interpolate import CubicSpline
        from fkpt2_observation import flat_lcdm_background, legendre
        actual = flat_lcdm_background(cosmology, self.config['solver']['zout'])
        factor = actual['h']/self.fiducial['h']
        parallel = factor*self.fiducial['H']/actual['H']
        perpendicular = factor*actual['D_M']/self.fiducial['D_M']
        stretch = np.sqrt((self.mu/parallel)**2+(1-self.mu**2)/perpendicular**2)
        true_k = self.measurement.p[:, None]*stretch
        if true_k.min() < k[0] or true_k.max() > k[-1]:
            raise ValueError('Power grid must cover the entire AP-remapped release window support')
        true_mu = self.mu/parallel/stretch
        interpolated = CubicSpline(k, multipoles, axis=1, extrapolate=False)(true_k)
        angular = np.einsum('lpm,lm->pm', interpolated, np.array([legendre(e, true_mu) for e in (0, 2, 4)]))
        observed = self.project @ angular.T/(parallel*perpendicular**2)
        return np.einsum('alkp,lp->ak', self.measurement.window, observed).ravel()


class DirectModel:
    """One fresh native model per prediction, with fixed CLASS spectra cached."""
    def __init__(self, config, data_path):
        self.config = config
        self.measurement = Measurement(data_path, config)
        self.parameter_names = tuple(config['parameters'])
        self.bounds = np.array([[p['min'], p['max']] for p in config['parameters'].values()])
        self.targets = [p['target'] for p in config['parameters'].values()]
        self.evaluations = 0
        self.cached_spectrum = None
        self.class_grid = None
        if 'spectrum_grid' in config:
            grid = config['spectrum_grid']
            self.class_grid = np.geomspace(grid['kmin'], grid['kmax'], grid['samples'])
        if not any(t.startswith('class.') for t in self.targets):
            from fkpt2_class import linear_spectrum
            self.cached_spectrum = linear_spectrum(config['class'], redshift=config['solver']['zout'],
                                                   k=self.class_grid, parameters=config['solver'])
        if config['observable'] == 'gsm':
            from fkpt2_observation import SurveyObservation
            specification = dict(config['observation_operator'])
            with np.load(data_path, allow_pickle=False) as bundle:
                specification['bin_edges'] = bundle['bin_edges'].tolist()
            specification['ap'] = dict(enabled=True, fiducial_class=self.measurement.metadata['fiducial_class'],
                                       fiducial_geometry=self.measurement.metadata['fiducial_geometry'])
            self.operator = SurveyObservation(design(config), specification)
            self.measurement.survey.validate_operator(self.operator)
        else:
            self.operator = PowerObservation(config, self.measurement)

    def predict(self, theta):
        import fkpt2
        theta = np.asarray(theta, float)
        if theta.shape != (len(self.parameter_names),) or not np.isfinite(theta).all() or np.any(theta < self.bounds[:, 0]) or np.any(theta > self.bounds[:, 1]):
            raise ValueError('Direct prediction lies outside the declared prior box')
        cosmology, settings = dict(self.config['class']), dict(self.config['solver'])
        options = dict(self.config.get('model_options', {}))
        for target, value in zip(self.targets, theta):
            if target.startswith('class.'):
                cosmology[target[6:]] = float(value)
            elif target.startswith('symmetron.'):
                options[target[10:]] = float(value)
            else:
                settings[target] = float(value)
        if self.config.get('bias_relation') == 'local_lagrangian':
            settings['bs2'] = -4*(settings['b1']-1)/7
            settings['b3nl'] = 32*(settings['b1']-1)/315
        if options:
            settings['modelOptions'] = ','.join(f'{key}={value:.17g}' for key, value in options.items())
        if self.config['observable'] == 'gsm':
            grid = self.config['grid']
            settings.update(gsm=True, smin=grid['s_range'][0], smax=grid['s_range'][1], Ns=grid['ns'])
        if self.cached_spectrum is None:
            if self.class_grid is None:
                result = fkpt2.compute_from_class(cosmology, redshift=settings['zout'], parameters=settings)
            else:
                result = fkpt2.compute_from_class(cosmology, redshift=settings['zout'], k=self.class_grid, parameters=settings)
        else:
            k, pk, synchronized = self.cached_spectrum
            settings.update({name: synchronized[name] for name in ('h', 'Om', 'zout')})
            result = fkpt2.compute(k, pk, parameters=settings)
        self.evaluations += 1
        if self.config['observable'] == 'gsm':
            table = result.gsm
            raw = table[:, [1+e//2 for e in self.config['grid']['ells']]].T.ravel()
            return self.operator.apply(raw, theta)
        return self.operator.apply(result.multipoles[:, 0], result.multipoles[:, 1:4].T, cosmology)


def solver_fingerprint():
    import fkpt2
    import classy
    implementation = importlib.import_module(classy.Class.__module__)
    return {'fkpt2': sha256(fkpt2.__file__), 'classy': sha256(implementation.__file__),
            'inference': sha256(__file__),
            'class_provider': sha256(importlib.import_module('fkpt2_class').__file__),
            'cobaya_adapter': sha256(Path(__file__).with_name('fkpt2_cobaya.py')),
            'observation': sha256(importlib.import_module('fkpt2_observation').__file__),
            'survey_data': sha256(importlib.import_module('fkpt2_survey_data').__file__),
            'training': sha256(importlib.import_module('fkpt2_emulator').__file__)}


def identity(config, data_path):
    # Network capacity and sampler tuning can change while exact targets stay
    # valid. Parameter targets and prior bounds define the emulator's domain.
    physics = {key: value for key, value in config.items()
               if key not in ('training', 'validation', 'mcmc', 'description', 'scope')}
    physics['parameters'] = {name: {key: value for key, value in p.items() if key in ('target', 'min', 'max')}
                             for name, p in config['parameters'].items()}
    return {'config_sha256': canonical_hash(physics), 'data_sha256': sha256(data_path), 'code': solver_fingerprint()}


def portable_identity(stamp):
    """Architecture-specific builds may change, but must be revalidated locally."""
    return {**stamp, 'code': {key: value for key, value in stamp['code'].items() if key not in ('fkpt2', 'classy')}}


def latin_hypercube(config, samples, seed):
    if samples < 1:
        raise ValueError('Need at least one design point')
    bounds = np.array([[p['min'], p['max']] for p in config['parameters'].values()])
    rng = np.random.default_rng(seed)
    unit = np.column_stack([(rng.permutation(samples)+rng.random(samples))/samples for _ in bounds])
    return bounds[:, 0]+unit*np.diff(bounds, axis=1)[:, 0]


_WORKER = None


def _initialize(config, data_path):
    global _WORKER
    _WORKER = DirectModel(config, data_path)


def _predict(theta):
    return _WORKER.predict(theta)


def predictions(config, data_path, points, workers):
    """Keep at most two tasks per worker queued; cancel unused work on failure."""
    if workers < 1:
        raise ValueError('Need at least one generation worker')
    if workers == 1:
        direct = DirectModel(config, data_path)
        yield from map(direct.predict, points)
        return
    from collections import deque
    tasks = iter(points)
    pool = ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context('spawn'),
                               initializer=_initialize, initargs=(config, str(Path(data_path).resolve())))
    pending = deque()
    try:
        for _ in range(2*workers):
            point = next(tasks, None)
            if point is None:
                break
            pending.append(pool.submit(_predict, point))
        while pending:
            yield pending.popleft().result()
            point = next(tasks, None)
            if point is not None:
                pending.append(pool.submit(_predict, point))
    finally:
        for task in pending:
            task.cancel()
        pool.shutdown(wait=True, cancel_futures=True)


def generate(config, data_path, output, *, samples=None, workers=1):
    """Checkpoint completed targets; restart requires identical physics/code/data."""
    if workers < 1:
        raise ValueError('Need at least one generation worker')
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    samples = samples or config['training']['samples']
    if samples < 12:
        raise ValueError('Need at least 12 training samples')
    x = latin_hypercube(config, samples, config['training']['seed'])
    measurement = Measurement(data_path, config)
    stamp = identity(config, data_path)
    y = []
    path = output/'dataset.npz'
    if path.exists():
        with np.load(path, allow_pickle=False) as old:
            if json.loads(str(old['metadata']))['identity'] != stamp or not np.array_equal(old['X'], x):
                raise ValueError('Existing dataset differs; choose a new output directory')
            y = list(old['y'])
    metadata = dict(identity=stamp, configuration=config, output_frame='observed',
                    statistic=measurement.metadata['statistic'], source=measurement.metadata,
                    ap_in_training=True, redshift=config['solver']['zout'])
    def checkpoint():
        with tempfile.NamedTemporaryFile(dir=output, delete=False) as stream:
            temporary = Path(stream.name)
            np.savez_compressed(stream, X=x, y=np.asarray(y), param_columns=list(config['parameters']),
                                bounds=[[p['min'], p['max']] for p in config['parameters'].values()],
                                s=measurement.x, ells=measurement.ells, metadata=json.dumps(metadata, allow_nan=False))
        os.replace(temporary, path)
    start = time.perf_counter()
    if len(y) < samples:
        try:
            for prediction in predictions(config, data_path, x[len(y):], workers):
                y.append(prediction)
                checkpoint()
                print(f'Target {len(y)}/{samples}, {time.perf_counter()-start:.1f}s', flush=True)
        finally:
            if y:
                checkpoint()
    return path


def train(config, data_path, output):
    from fkpt2_emulator import train_dataset
    output = Path(output)
    with np.load(output/'dataset.npz', allow_pickle=False) as bundle:
        metadata = json.loads(str(bundle['metadata']))
        if metadata['identity'] != identity(config, data_path) or len(bundle['y']) != len(bundle['X']):
            raise ValueError('Dataset is stale or incomplete')
    settings = {key: value for key, value in config['training'].items() if key != 'samples'}
    train_dataset(output/'dataset.npz', output/'model.fkem', observable='vector', **settings)


def validate(config, data_path, output, *, samples=None, workers=1):
    """Fresh independent points plus a solver refinement at the reference point."""
    import copy
    import fkpt2
    output = Path(output)
    report_path = output/'validation.json'
    # A failed rerun must invalidate a previously successful gate immediately.
    atomic_json(report_path, {'passed': False, 'status': 'validation running'})
    model = fkpt2.Emulator(output/'model.fkem')
    stamp = identity(config, data_path)
    if portable_identity(model.metadata['identity']) != portable_identity(stamp):
        raise ValueError('Model is stale: physics, implementation or data changed')
    count = samples or config['validation']['samples']
    points = latin_hypercube(config, count, config['training']['seed']+1000003)
    with np.load(output/'dataset.npz', allow_pickle=False) as bundle:
        if any(np.any(np.all(bundle['X'] == point, axis=1)) for point in points):
            raise ValueError('Validation points overlap training points')
    direct = DirectModel(config, data_path)
    measurement = direct.measurement
    truth = np.array(list(predictions(config, data_path, points, workers)))
    predicted = model.predict(points)
    def error_chi2(residual):
        white = residual @ measurement.whitener.T
        return measurement.policy['precision_scale']*np.sum(white*white, axis=-1)
    errors = error_chi2(predicted-truth)
    delta_logp = np.array([measurement.logp(p)-measurement.logp(t) for p, t in zip(predicted, truth)])
    reference = np.array([p['ref'] for p in config['parameters'].values()])
    refined = copy.deepcopy(config)
    for key in ('nquadSteps', 'Nk', 'clpt_Nk', 'Nk_qFunctionsQuad', 'NqperLogDecade', 'Nr', 'gsm_sizeyT', 'gsm_NGL'):
        if key in refined['solver']:
            refined['solver'][key] *= 2
    if config['observable'] == 'gsm':
        refined['grid']['ns'] = 2*(refined['grid']['ns']-1)+1
        for key in ('angular_points', 'radial_points'):
            refined['observation_operator'][key] *= 2
    else:
        refined['angular_points'] *= 2
    numerical_error = float(error_chi2(DirectModel(refined, data_path).predict(reference)-direct.predict(reference)))
    limits = config['validation']
    maximum = float(errors.max())
    passed = bool(count >= limits['samples'] and maximum <= limits['max_emulator_chi2']
                  and np.abs(delta_logp).max() <= limits['max_abs_delta_loglike']
                  and numerical_error <= limits['max_numerical_chi2'])
    report = dict(passed=passed, identity=stamp, model_sha256=sha256(output/'model.fkem'),
                  validation_samples=count, max_emulator_chi2=maximum, mean_emulator_chi2=float(errors.mean()),
                  max_abs_delta_loglike=float(np.abs(delta_logp).max()), reference_numerical_chi2=numerical_error,
                  limits=limits, scope='Independent prior-box emulator check; numerical refinement at one reference point. No simulation calibration or posterior-convergence claim.')
    np.savez_compressed(output/'validation.npz', X=points, truth=truth, prediction=predicted, error_chi2=errors,
                        delta_loglike=delta_logp, reference=reference)
    atomic_json(report_path, report)
    return report


class InferenceModel:
    """Load one resident model per MPI rank; reject unvalidated emulator use."""
    def __init__(self, config_path, data_path, model_dir, backend='emulator'):
        self.config = load_config(config_path)
        self.measurement = Measurement(data_path, self.config)
        self.parameter_names = tuple(self.config['parameters'])
        if backend == 'direct':
            self.model = DirectModel(self.config, data_path)
        elif backend == 'emulator':
            import fkpt2
            model_dir = Path(model_dir)
            report = json.loads((model_dir/'validation.json').read_text())
            if (report.get('passed') is not True or report['identity'] != identity(self.config, data_path)
                    or report.get('limits') != self.config['validation']
                    or report['model_sha256'] != sha256(model_dir/'model.fkem')):
                raise ValueError('Emulator accuracy gate failed or is stale; generate, train and validate again')
            self.model = fkpt2.Emulator(model_dir/'model.fkem')
            if tuple(self.model.parameter_names) != self.parameter_names:
                raise ValueError('Model parameter order differs from the configuration')
        else:
            raise ValueError('Backend must be direct or emulator')

    def logp(self, parameters):
        theta = np.array([parameters[name] for name in self.parameter_names])
        return self.measurement.logp(self.model.predict(theta))


def cobaya_info(config_path, data_path, model_dir, output, *, backend='emulator', max_samples=None):
    config = load_config(config_path)
    params = {}
    for name, specification in config['parameters'].items():
        params[name] = dict(prior={'min': specification['min'], 'max': specification['max']},
                            ref={'dist': 'norm', 'loc': specification['ref'], 'scale': specification['proposal']},
                            proposal=specification['proposal'])
    sampler = dict(config['mcmc'])
    if max_samples is not None:
        sampler['max_samples'] = max_samples
    return dict(likelihood={'fkpt2_cobaya.SurveyLikelihood': {
        'config_path': str(Path(config_path).resolve()), 'data_path': str(Path(data_path).resolve()),
        'model_dir': str(Path(model_dir).resolve()), 'backend': backend,
        'input_params': list(params)}}, params=params, sampler={'mcmc': sampler},
        output=str(Path(output).resolve()))

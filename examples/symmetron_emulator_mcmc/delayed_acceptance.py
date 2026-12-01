"""Native-target delayed acceptance, using a fixed neural network for proposals.

Each proposal is a fixed-length subchain of symmetric Gaussian MH transitions
reversible with respect to the surrogate. The outer acceptance ratio is
exp[(log pi(y)-log pi(x))-(log surrogate(y)-log surrogate(x))].
Rejected inner moves and rejected native corrections are retained by Cobaya.
A state-independent mixture with ordinary native MH protects exploration when
the surrogate is poor. Neither branch targets the uncorrected emulator.

References: Christen & Fox (2005), doi:10.1198/106186005X76983;
Lykkegaard et al. (2023), doi:10.1137/22M1476770 (reversible subchains).
"""
import json
from pathlib import Path
import time

import numpy as np
from cobaya.samplers.mcmc.mcmc import MCMC


def log_accept(log_ratio, rng):
    if np.isnan(log_ratio):
        raise ValueError('Nonfinite acceptance ratio')
    return bool(log_ratio >= 0 or rng.standard_exponential() > -log_ratio)


def surrogate_transition(point, logp, approximate, factor, rng, steps):
    """A power of one reversible MH kernel; covariance fixed within the call."""
    point = np.array(point, copy=True)
    accepted = 0
    for _ in range(steps):
        trial = point+factor@rng.normal(size=len(point))
        proposed = approximate(trial)
        if log_accept(proposed-logp, rng):
            point, logp = trial, proposed
            accepted += 1
    return point, logp, accepted


class NativeCorrectedMCMC(MCMC):
    surrogate_config: str = ''
    surrogate_data: str = ''
    surrogate_model: str = ''
    screening_output: str = ''
    subchain_steps: int = 12
    direct_fraction: float = .1

    def initialize(self):
        if self.drag or self.temperature not in (None, 1):
            raise ValueError('Native correction requires drag=False and temperature=1')
        if self.subchain_steps < 1 or not 0 < self.direct_fraction <= 1:
            raise ValueError('Positive subchain length and direct fraction in (0,1] required')
        self._load_surrogate()
        self._counts = dict(outer_iterations=0, native_evaluations=0,
                            native_accepted=0, direct_iterations=0,
                            surrogate_steps=0, surrogate_accepted=0,
                            correction_attempts=0, correction_accepted=0)
        self._last_screen_dump = time.monotonic()
        self._factor_covariance = None
        super().initialize()
        # Cobaya defaults to eight significant digits. Preserve the full
        # floating-point state for deterministic native audits and resumption.
        self.collection.n_float = 17
        self.collection._numpy_fmts = [
            f'%{self.collection._width_col(col)}.17g' for col in self.collection.data.columns]
        # Inner kernels must all have the same covariance and a symmetric
        # Gaussian proposal. Do not compose Cobaya's cycling block directions:
        # a fixed ordered product of distinct reversible kernels need not be
        # reversible. Cobaya still learns the outer covariance as usual.
        if tuple(self.model.parameterization.sampled_params()) != self._names:
            raise ValueError('Native/surrogate sampled parameter order differs')
        if getattr(self.model.prior, 'external', {}):
            raise ValueError('Only the declared independent uniform priors are supported')

    def _load_surrogate(self):
        import fkpt2
        from fkpt2_inference import Measurement, identity, load_config
        self._config = load_config(self.surrogate_config)
        self._names = tuple(self._config['parameters'])
        self._bounds = np.array([[p['min'], p['max']] for p in self._config['parameters'].values()])
        self._emulator = fkpt2.Emulator(self.surrogate_model)
        metadata = self._emulator.metadata
        if isinstance(metadata, str):
            metadata = json.loads(metadata)
        if (tuple(self._emulator.parameter_names) != self._names
                or not np.array_equal(self._emulator.bounds, self._bounds)
                or metadata['identity'] != identity(self._config, self.surrogate_data)):
            raise ValueError('Surrogate belongs to another physical target or runtime')
        self._measurement = Measurement(self.surrogate_data, self._config)

    def _approximate(self, point):
        if np.any(point < self._bounds[:, 0]) or np.any(point > self._bounds[:, 1]):
            return -np.inf
        result = float(self._measurement.logp(self._emulator.predict(point)))
        if not np.isfinite(result):
            raise ValueError('Surrogate must be finite throughout the native prior support')
        # The uniform-prior normalization is constant, so it cancels in ratios.
        return result

    def get_new_sample_metropolis(self):
        current = self.current_point.values
        covariance = self.proposer.get_covariance()
        if self._factor_covariance is None or not np.array_equal(covariance, self._factor_covariance):
            self._factor_covariance = covariance.copy()
            self._factor = np.linalg.cholesky(covariance)*(self.proposal_scale/np.sqrt(len(current)))
        self._counts['outer_iterations'] += 1
        # Discarded burn-in uses ordinary native MH so an inaccurate surrogate
        # cannot obstruct the initial descent from dispersed prior starts.
        # Once burn-in ends, the fixed mixture below targets the same native pi.
        direct = self.burn_in_left > 0 or self._rng.random() < self.direct_fraction
        if direct:
            self._counts['direct_iterations'] += 1
            trial = current+self._factor@self._rng.normal(size=len(current))
            trial_results = self.model.logposterior(trial)
            self._counts['native_evaluations'] += int(trial_results.logprior != -np.inf)
            accept = self.metropolis_accept(trial_results.logpost, self.current_point.logpost)
        else:
            before = self._approximate(current)
            trial, after, moved = surrogate_transition(current, before, self._approximate,
                                                       self._factor, self._rng, self.subchain_steps)
            self._counts['surrogate_steps'] += self.subchain_steps
            self._counts['surrogate_accepted'] += moved
            if np.array_equal(trial, current):
                # A self-loop needs no native call. Use the real current result
                # so Cobaya's rejection accounting retains the correct priors.
                self.process_accept_or_reject(False, trial, self.current_point.results)
                self._maybe_dump_screening()
                return False
            trial_results = self.model.logposterior(trial)
            self._counts['native_evaluations'] += 1
            self._counts['correction_attempts'] += 1
            correction = (trial_results.logpost-self.current_point.logpost)-(after-before)
            accept = self.metropolis_accept(correction, 0.)
            self._counts['correction_accepted'] += int(accept)
        self._counts['native_accepted'] += int(accept)
        self.process_accept_or_reject(accept, trial, trial_results)
        self._maybe_dump_screening()
        return accept

    def _maybe_dump_screening(self, force=False):
        if self.screening_output and (force or time.monotonic()-self._last_screen_dump >= 60):
            from cobaya.mpi import rank
            from fkpt2_inference import atomic_json
            path = Path(self.screening_output+f'.{rank()+1}.json')
            previous = json.loads(path.read_text()) if path.exists() else {}
            session = getattr(self, '_screen_session', None)
            if session is None:
                self._screen_session = time.time_ns()
            if previous.get('session') == self._screen_session:
                baseline = previous.get('previous_sessions', {})
            else:
                baseline = previous.get('totals', {})
            totals = {k:int(v+baseline.get(k, 0)) for k,v in self._counts.items()}
            atomic_json(path, dict(session=self._screen_session, current_session=self._counts,
                previous_sessions=baseline, totals=totals, native_target=True,
                subchain_steps=self.subchain_steps, direct_fraction=self.direct_fraction,
                note='Counts exclude Cobaya initialization and speed measurements; all stored log posteriors are native'))
            self._last_screen_dump = time.monotonic()

    def close(self):
        if hasattr(self, '_counts'):
            self._maybe_dump_screening(force=True)
        super().close()

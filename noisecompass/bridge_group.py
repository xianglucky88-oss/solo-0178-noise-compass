"""Conditional stochastic bridge paths claimed in batches per diffusion job.

A :class:`BridgeGroup` owns jobs that each declare an initial diagonal Gaussian
or Gaussian-mixture model, a fixed terminal reading, its time, and the list of
times whose readings will be needed. A sample's full conditional path is
generated lazily on first claim but every variate is addressed by the fixed
seed, sample number and chain segment, so claiming times in any order, in
several batches, as a supplement or as a re-claim always returns the identical
reading on the identical path. Invalid jobs or claim entries are rejected in
isolation and never affect the rest of the group.
"""
from dataclasses import dataclass
from math import fsum, isfinite

from .bridge_math import (bridge_theory, conditional_joint,
                          model_parts, terminal_posterior)
from .bridge_moments import empirical_covariance, empirical_marginal
from .bridge_rng import categorical_draw, gaussian_draw
from .bridge_tolerance import numerical_bound
from .gaussian import Gaussian
from .mixture import Mixture
from .vector import vector

_MAX_JOBS = 128
_MAX_SAMPLES = 10_000


@dataclass(frozen=True)
class BridgeJob:
    key: str
    model: object
    terminal_time: float
    terminal_state: tuple
    times: tuple
    sample_count: int
    seed: int


@dataclass(frozen=True)
class Reading:
    sample: int
    time: float
    state: tuple


@dataclass(frozen=True)
class RejectedClaim:
    sample: object
    time: object
    reason: str


@dataclass(frozen=True)
class ClaimReceipt:
    key: str
    delivered: tuple
    reclaimed: tuple
    rejected: tuple

    @property
    def ok(self):
        return not self.rejected


class BridgeGroup:
    """Holds bridge jobs and the claim ledger shared by their samples."""

    def __init__(self, schedule):
        self._schedule = schedule
        self._jobs = {}
        self._records = {}
        self._paths = {}
        self._delivery_order = {}

    # ------------------------------------------------------------------ setup
    def add_job(self, key, model, terminal_time, terminal_state, times,
                sample_count, seed):
        if not isinstance(key, str) or not key:
            raise ValueError('bridge job key must be a non-empty string')
        if key in self._jobs or len(self._jobs) >= _MAX_JOBS:
            raise ValueError('bridge job key must be unique within the job limit')
        if not isinstance(model, (Gaussian, Mixture)):
            raise ValueError('expected a diagonal Gaussian or Gaussian mixture model')
        schedule_end = self._schedule.times[-1]
        if type(terminal_time) is not float or not isfinite(terminal_time) or not (
                self._schedule.times[0] <= terminal_time <= schedule_end):
            raise ValueError('terminal time outside schedule range')
        if type(seed) is not int:
            raise ValueError('seed must be an integer')
        if type(sample_count) is not int or not 1 <= sample_count <= _MAX_SAMPLES:
            raise ValueError('sample count must be between 1 and the sample limit')
        terminal_state = vector(terminal_state)
        dimension, _, _, _ = model_parts(model)
        if len(terminal_state) != dimension:
            raise ValueError('terminal state dimension does not match the model')
        declared = tuple(dict.fromkeys(times))
        if (not declared or any(type(t) is not float or not isfinite(t)
                                for t in declared)
                or any(not self._schedule.times[0] <= t <= terminal_time
                       for t in declared)):
            raise ValueError('claimed times must be finite schedule times not after the terminal time')
        if terminal_time in declared:
            declared = tuple(t for t in declared if t != terminal_time)
        job = BridgeJob(key, model, terminal_time, terminal_state,
                        declared, sample_count, seed)
        self._jobs[key] = job
        self._records[key] = {sample: {} for sample in range(sample_count)}
        self._delivery_order[key] = []
        return job

    def add_jobs(self, specs):
        """Submit many jobs; an invalid spec is rejected without its neighbours."""
        outcomes = []
        for spec in specs:
            try:
                job = self.add_job(**spec)
            except (ValueError, TypeError) as error:
                outcomes.append((spec.get('key') if isinstance(spec, dict) else None,
                                 str(error)))
            else:
                outcomes.append((job.key, None))
        return tuple(outcomes)

    def job(self, key):
        return self._jobs[key]

    # ------------------------------------------------------------- path draws
    def _chain(self, job):
        return tuple(sorted((*job.times, job.terminal_time)))

    def _sample_path(self, key, sample):
        cached = self._paths.get((key, sample))
        if cached is not None:
            return cached
        job = self._jobs[key]
        _, comp_means, comp_vars, _ = model_parts(job.model)
        _, responsibilities = terminal_posterior(
            self._schedule, job.terminal_time, job.terminal_state, job.model)
        component = (0 if len(responsibilities) == 1
                     else categorical_draw(job.seed, sample, 'component',
                                           responsibilities))
        # The conditional joint covers the non-terminal chain times; the
        # terminal reading is fixed separately.
        chain = tuple(time for time in self._chain(job)
                      if time != job.terminal_time)
        cond_means, factors = conditional_joint(
            self._schedule, chain, job.terminal_time, job.terminal_state,
            comp_means[component], comp_vars[component])
        dimension = len(job.terminal_state)
        # Address each standard normal by chain row and dimension so the draw is
        # independent of which times get claimed or in which batches.
        innovations = [
            [gaussian_draw(job.seed, sample, 'noise', row * dimension + col)
             for col in range(dimension)]
            for row in range(len(chain))]
        states = {job.terminal_time: job.terminal_state}
        for row, time in enumerate(chain):
            states[time] = tuple(
                cond_means[col][row]
                + fsum(factors[col][row][j] * innovations[j][col]
                       for j in range(row + 1))
                for col in range(dimension))
        self._paths[(key, sample)] = states
        return states

    # ----------------------------------------------------------------- claims
    def claim(self, key, samples, times):
        """Deliver readings for the sample/time pairs, split into batches freely."""
        if key not in self._jobs:
            raise ValueError('unknown bridge job key')
        job = self._jobs[key]
        allowed = set(job.times)
        allowed.add(job.terminal_time)
        delivered, reclaimed, rejected = [], [], []
        for sample in samples:
            if type(sample) is not int or not 0 <= sample < job.sample_count:
                for time in times:
                    rejected.append(RejectedClaim(sample, time, 'sample number outside the job'))
                continue
            path = self._sample_path(key, sample)
            for time in times:
                if type(time) is not float or time not in allowed:
                    rejected.append(RejectedClaim(sample, time, 'time outside the declared job'))
                    continue
                ledger = self._records[key][sample]
                reading = Reading(sample, time, path[time])
                if time in ledger:
                    if ledger[time] != reading.state:
                        raise AssertionError('bridge path lost determinism')
                    reclaimed.append(reading)
                    continue
                ledger[time] = reading.state
                self._delivery_order[key].append((sample, time))
                delivered.append(reading)
        return ClaimReceipt(key, tuple(delivered), tuple(reclaimed), tuple(rejected))

    def records(self, key):
        """Immutable snapshot of the claim ledger: sample -> time -> state."""
        return {sample: dict(values) for sample, values in self._records[key].items()}

    # ---------------------------------------------------------------- reports
    def theoretical_moments(self, key, pairs=()):
        job = self._jobs[key]
        query_times = (*job.times, job.terminal_time)
        means, variances, covariances = bridge_theory(
            self._schedule, query_times, job.terminal_time,
            job.terminal_state, job.model)
        marginals = {}
        for time in query_times:
            marginals[time] = {
                'mean': means[time],
                'variance': variances[time],
                'mean_bound': tuple(numerical_bound(v) for v in means[time]),
                'variance_bound': tuple(numerical_bound(v) for v in variances[time]),
            }
        pair_report = {}
        for left, right in pairs:
            self._require_pair(key, left, right)
            values = covariances[(left, right)]
            pair_report[(left, right)] = {
                'covariance': values,
                'bound': tuple(numerical_bound(v) for v in values),
            }
        return {'times': marginals, 'covariances': pair_report}

    def empirical_moments(self, key, pairs=()):
        records = self._records[key]
        job = self._jobs[key]
        marginals = {time: empirical_marginal(records, time)
                     for time in (*job.times, job.terminal_time)}
        pair_report = {}
        for left, right in pairs:
            self._require_pair(key, left, right)
            pair_report[(left, right)] = empirical_covariance(records, left, right)
        return {'times': marginals, 'covariances': pair_report}

    def _require_pair(self, key, left, right):
        job = self._jobs[key]
        allowed = (*job.times, job.terminal_time)
        if left not in allowed or right not in allowed:
            raise ValueError('covariance query times must belong to the job')

    def incremental_reconciliation(self, key, pairs=()):
        """Re-accumulate every receipt in delivery order and compare centrally.

        Returns the per-pair maximum discrepancy found; zero means the
        incremental ledger and the centralized sample-numbered accounting agree
        within the deterministic numerical bound.
        """
        job = self._jobs[key]
        running = {sample: {} for sample in range(job.sample_count)}
        for sample, time in self._delivery_order[key]:
            running[sample][time] = self._records[key][sample][time]
        worst = 0.0
        for time in (*job.times, job.terminal_time):
            incremental = empirical_marginal(running, time)
            centralized = empirical_marginal(self._records[key], time)
            worst = max(worst, _report_gap(incremental, centralized, ('mean', 'variance')))
        for left, right in pairs:
            self._require_pair(key, left, right)
            incremental = empirical_covariance(running, left, right)
            centralized = empirical_covariance(self._records[key], left, right)
            worst = max(worst, _report_gap(
                incremental, centralized, ('left_mean', 'right_mean', 'covariance')))
        return worst


def _report_gap(incremental, centralized, fields):
    if incremental['samples'] != centralized['samples']:
        return float('inf')
    if incremental['samples'] == 0:
        return 0.0
    gap = 0.0
    for field in fields:
        for a, b in zip(incremental[field], centralized[field]):
            gap = max(gap, abs(a - b) / numerical_bound(b))
    return gap

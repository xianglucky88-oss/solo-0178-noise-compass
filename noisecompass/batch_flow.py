"""Round-robin probability-flow jobs with a shared evaluation allowance."""
from collections import deque
from dataclasses import dataclass

from .adaptive_path import AdaptivePath
from .density import density_result
from .field import extended_field, probability_field
from .state import SolverOptions, Trajectory
from .vector import vector


@dataclass(frozen=True)
class BatchProgress:
    evaluations: int
    total_evaluations: int
    paused: tuple[str, ...]
    complete: tuple[str, ...]
    exhausted: tuple[str, ...]
    underflow: tuple[str, ...]
    failed: tuple[str, ...]


@dataclass(frozen=True)
class FlowFailure:
    last_valid: Trajectory
    attempted_evaluations: int
    error_type: str
    message: str


class FlowBatch:
    """Run independent transport and likelihoods with one proposal per turn.

    Jobs retain complete local solver state between calls. Allowance is for
    this call, in vector-field evaluations. A remainder below four is unused;
    no RK proposal is split. The queue survives pauses and preserves fairness.
    If a callback fails, only attempted evaluations are charged and the job
    is isolated with its last valid trajectory. Terminal densities are
    evaluated once on completion and do not consume vector-field evaluations.
    """

    def __init__(self, schedule):
        self._schedule = schedule
        self._paths = {}
        self._pending = deque()
        self._terminal = {}
        self._failed = {}
        self._completed_densities = {}
        self._total = 0

    def _register(self, key, field, state, start, stop, options):
        if not isinstance(key, str) or not key or key in self._paths or len(self._paths) >= 128:
            raise ValueError('expected a unique flow job key within the 128-job limit')
        path = AdaptivePath(self._schedule, field, start, stop, state, options)
        self._paths[key] = path
        if path.proposal() is not None:
            self._pending.append(key)

    def add_transport(self, key, score, state, start, stop, options=SolverOptions()):
        if not callable(score):
            raise ValueError('expected a score callback')
        self._register(key, probability_field(self._schedule, score), vector(state), start, stop, options)

    def add_likelihood(self, key, differential, terminal_logpdf, state, start, stop, options=SolverOptions()):
        if not callable(differential) or not callable(terminal_logpdf):
            raise ValueError('expected differential and terminal density callbacks')
        values = (*vector(state), 0.0)
        self._register(key, extended_field(self._schedule, differential), values, start, stop, options)
        self._terminal[key] = terminal_logpdf
        self._finish_likelihood(key, self._paths[key])

    def _record_failure(self, key, path, error):
        self._failed[key] = FlowFailure(path.snapshot(), path.attempted, type(error).__name__, str(error))

    def _finish_likelihood(self, key, path):
        if path.status == 'complete' and key in self._terminal:
            try:
                self._completed_densities[key] = density_result(path.snapshot(), self._terminal[key])
            except Exception as error:
                self._record_failure(key, path, error)

    def advance(self, evaluations):
        if type(evaluations) is not int or evaluations < 0:
            raise ValueError('expected a nonnegative evaluation allowance')
        spent = 0
        while self._pending and spent + 4 <= evaluations:
            key = self._pending[0]
            path = self._paths[key]
            target = path.proposal()
            attempted = path.attempted
            try:
                path.apply(target)
            except Exception as error:
                self._record_failure(key, path, error)
            else:
                self._finish_likelihood(key, path)
            self._pending.popleft()
            charged = path.attempted - attempted
            spent += charged
            self._total += charged
            if key not in self._failed and path.proposal() is not None:
                self._pending.append(key)
        by_status = {status: [] for status in ('complete', 'budget_exhausted', 'step_underflow')}
        for key, path in self._paths.items():
            if key not in self._failed and path.status != 'paused':
                by_status[path.status].append(key)
        return BatchProgress(spent, self._total, tuple(self._pending), tuple(by_status['complete']),
                             tuple(by_status['budget_exhausted']), tuple(by_status['step_underflow']), tuple(self._failed))

    def result(self, key):
        if key in self._failed:
            return self._failed[key]
        if key in self._completed_densities:
            return self._completed_densities[key]
        path = self._paths[key].snapshot()
        if key in self._terminal:
            return density_result(path, self._terminal[key])
        return path

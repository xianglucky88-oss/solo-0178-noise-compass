"""Round-robin probability-flow jobs with a shared model-sample allowance."""
from collections import deque
from dataclasses import dataclass

from .adaptive_path import AdaptivePath
from .density import density_result
from .field import extended_value, probability_value
from .state import SolverOptions, Trajectory
from .vector import vector


@dataclass(frozen=True)
class JobUsage:
    """Per-job sample accounting: sent, inside recorded steps, and in flight."""

    key: str
    sent: int
    recorded: int
    pending: int


@dataclass(frozen=True)
class BatchProgress:
    evaluations: int
    total_evaluations: int
    paused: tuple[str, ...]
    complete: tuple[str, ...]
    exhausted: tuple[str, ...]
    underflow: tuple[str, ...]
    failed: tuple[str, ...]
    usage: tuple[JobUsage, ...] = ()


@dataclass(frozen=True)
class FlowFailure:
    last_valid: Trajectory
    attempted_evaluations: int
    error_type: str
    message: str


@dataclass(frozen=True)
class Sample:
    """One model evaluation, attributed to the job that needs it."""

    identity: tuple[str, int]
    key: str
    kind: str
    stage: int
    time: float
    input: tuple


@dataclass(frozen=True)
class SampleRequest:
    """Samples from distinct jobs that share one model request."""

    samples: tuple[Sample, ...]

    def __len__(self):
        return len(self.samples)

    def __iter__(self):
        return iter(self.samples)


@dataclass(frozen=True)
class SampleReply:
    """A model's answer for one sample identity; replies may arrive in any order."""

    identity: tuple[str, int]
    value: object = None
    error: Exception | None = None


class FlowBatch:
    """Run independent transport and likelihoods against one sample allowance.

    Jobs keep complete local solver state between calls. The allowance counts
    individual model samples, so a share smaller than a full RK step still
    advances each pending job instead of staying idle. ``request`` and
    ``deliver`` let one model answer several jobs at once: a request holds
    transport and likelihood samples from different jobs, each sample carries
    its job identity, and replies are matched by identity in any order. A
    request holds at most one sample per job because later RK stages depend on
    earlier replies.

    Samples are charged when the request is formed, including replies that
    fail or never arrive. A failed sample isolates only its job, which keeps
    its last accepted state and its last confirmed trajectory; other jobs in
    the same request carry on. Every job keeps its own ``options.evaluations``
    ceiling and the usual ``budget_exhausted``/``step_underflow`` statuses.
    Rejected steps keep the accepted state. Terminal densities are evaluated
    once on completion and do not consume samples.
    """

    def __init__(self, schedule):
        self._schedule = schedule
        self._paths = {}
        self._models = {}
        self._pending = deque()
        self._terminal = {}
        self._failed = {}
        self._completed_densities = {}
        self._outstanding = None
        self._total = 0

    def _register(self, key, field, model, state, start, stop, options):
        if (not isinstance(key, str) or not key or key in self._paths
                or len(self._paths) >= 128):
            raise ValueError('expected a unique flow job key within the 128-job limit')
        path = AdaptivePath(self._schedule, field, start, stop, state, options)
        self._paths[key] = path
        self._models[key] = model
        if path.proposal() is not None:
            self._pending.append(key)

    def add_transport(self, key, score, state, start, stop, options=SolverOptions()):
        if not callable(score):
            raise ValueError('expected a score callback')
        field = lambda t, x: probability_value(self._schedule, t, x, score(t, x))
        self._register(key, field, ('transport', score), vector(state), start, stop, options)

    def add_likelihood(self, key, differential, terminal_logpdf, state, start, stop,
                       options=SolverOptions()):
        if not callable(differential) or not callable(terminal_logpdf):
            raise ValueError('expected differential and terminal density callbacks')
        values = (*vector(state), 0.0)
        field = lambda t, joined: extended_value(self._schedule, t, joined[:-1],
                                                 differential(t, joined[:-1]))
        self._register(key, field, ('likelihood', differential), values,
                       start, stop, options)
        self._terminal[key] = terminal_logpdf
        self._finish_likelihood(key, self._paths[key])

    def _finish_likelihood(self, key, path):
        if (path.status == 'complete' and key in self._terminal
                and key not in self._completed_densities and key not in self._failed):
            try:
                self._completed_densities[key] = density_result(path.snapshot(),
                                                                self._terminal[key])
            except Exception as error:
                self._record_failure(key, path, error)

    def _record_failure(self, key, path, error):
        self._failed[key] = FlowFailure(path.snapshot(), path.attempted,
                                        type(error).__name__, str(error))

    def _fail_job(self, key, path, error):
        path.cancel()
        self._record_failure(key, path, error)

    def _field_value(self, key, sample, raw):
        """Turn one raw model answer into the augmented field value."""
        if sample.kind == 'likelihood':
            return extended_value(self._schedule, sample.time, sample.input, raw)
        return probability_value(self._schedule, sample.time, sample.input, raw)

    def request(self, evaluations):
        """Collect up to ``evaluations`` samples, at most one per pending job.

        Samples are charged as soon as the request is formed, before the
        model has answered. The returned request must be passed to
        :meth:`deliver` before another request is formed. A job appears at
        most once per request; later RK stages wait for earlier replies.
        """
        if type(evaluations) is not int or evaluations < 0:
            raise ValueError('expected a nonnegative sample allowance')
        if self._outstanding is not None:
            raise ValueError('deliver the previous sample request first')
        samples = []
        offered = len(self._pending)
        while len(samples) < evaluations and offered:
            offered -= 1
            key = self._pending.popleft()
            if key in self._failed:
                continue
            path = self._paths[key]
            if not path.begin():
                continue
            index, stage, time, state = path.dispatch()
            kind, _callback = self._models[key]
            model_input = state[:-1] if kind == 'likelihood' else state
            samples.append(Sample((key, index), key, kind, stage, time, model_input))
            self._pending.append(key)
            self._total += 1
        request = SampleRequest(tuple(samples))
        self._outstanding = request
        return request

    def _normalize_replies(self, request, replies):
        identities = {sample.identity for sample in request.samples}
        answers = {}
        if isinstance(replies, dict):
            replies = tuple(SampleReply(identity,
                                        None if isinstance(value, Exception) else value,
                                        value if isinstance(value, Exception) else None)
                            for identity, value in replies.items())
        for reply in replies:
            identity = tuple(reply.identity)
            if identity not in identities:
                raise ValueError('reply does not belong to the outstanding request')
            if identity in answers:
                raise ValueError('duplicate reply for one sample identity')
            answers[identity] = reply
        return answers

    def deliver(self, request, replies):
        """Apply identity-addressed model replies; a missing reply fails its job."""
        if request is not self._outstanding:
            raise ValueError('expected the outstanding sample request')
        answers = self._normalize_replies(request, replies)
        self._outstanding = None
        by_job = {}
        for sample in request.samples:
            by_job.setdefault(sample.key, []).append(sample)
        for key, samples in by_job.items():
            path = self._paths[key]
            if key in self._failed:
                continue
            for sample in samples:
                reply = answers.get(sample.identity)
                if reply is None:
                    self._fail_job(key, path, RuntimeError('missing model reply'))
                    break
                if reply.error is not None:
                    self._fail_job(key, path, reply.error)
                    break
                try:
                    settled = path.feed(self._field_value(key, sample, reply.value))
                except Exception as error:
                    self._fail_job(key, path, error)
                    break
                if settled:
                    self._finish_likelihood(key, path)
        return self._progress(len(request.samples))

    def evaluate(self, sample):
        """Answer one sample with this batch's own model callbacks."""
        _kind, callback = self._models[sample.key]
        try:
            return SampleReply(sample.identity, value=callback(sample.time, sample.input))
        except Exception as error:
            return SampleReply(sample.identity, error=error)

    def advance(self, evaluations):
        """Spend one shared sample allowance, answering the model in-process."""
        if type(evaluations) is not int or evaluations < 0:
            raise ValueError('expected a nonnegative evaluation allowance')
        spent = 0
        while spent < evaluations:
            request = self.request(evaluations - spent)
            if not request.samples:
                break
            self.deliver(request, [self.evaluate(sample) for sample in request.samples])
            spent += len(request.samples)
        return self._progress(spent)

    def _usage(self, key):
        path = self._paths[key]
        sent = path.attempted
        recorded = path.evaluations
        return JobUsage(key, sent, recorded, sent - recorded)

    def audits(self):
        """Report sent, step-recorded, and not-yet-recorded samples per job."""
        return tuple(self._usage(key) for key in self._paths)

    def audit(self, key):
        if key not in self._paths:
            raise KeyError(key)
        return self._usage(key)

    def _progress(self, spent):
        paused = [key for key in self._pending
                  if key not in self._failed
                  and (self._paths[key].has_partial
                       or self._paths[key].status == 'paused')]
        statuses = {'complete': [], 'budget_exhausted': [], 'step_underflow': []}
        for key, path in self._paths.items():
            if key not in self._failed and path.status in statuses:
                statuses[path.status].append(key)
        return BatchProgress(spent, self._total, tuple(paused),
                             tuple(statuses['complete']),
                             tuple(statuses['budget_exhausted']),
                             tuple(statuses['step_underflow']),
                             tuple(self._failed), self.audits())

    def result(self, key):
        if key not in self._paths:
            raise KeyError(key)
        if key in self._failed:
            return self._failed[key]
        if key in self._completed_densities:
            return self._completed_densities[key]
        path = self._paths[key].snapshot()
        if key in self._terminal:
            return density_result(path, self._terminal[key])
        return path

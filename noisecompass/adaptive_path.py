"""A resumable RK23 trajectory with accepted-state and proposal state separate."""
from .breakpoints import checkpoints
from .control import next_step
from .rk23 import propose
from .state import Step, Trajectory
from .tolerance import normalized_error


class AdaptivePath:
    def __init__(self, schedule, field, start, stop, state, options):
        self._bounds = checkpoints(schedule, start, stop)
        self._segment = 0
        self._direction = 1 if stop >= start else -1
        self._time, self._state = start, tuple(state)
        self._field, self._options = field, options
        self._magnitude = options.initial_step
        self._steps = []
        self._attempted = 0
        self._status = 'paused' if self._bounds else 'complete'

    @property
    def evaluations(self):
        return 4 * len(self._steps)

    @property
    def attempted(self):
        return self._attempted

    @property
    def status(self):
        return self._status

    def proposal(self):
        """Prepare one affordable step; settle zero-evaluation terminal states."""
        if self._status != 'paused':
            return None
        bound = self._bounds[self._segment]
        remaining = abs(bound - self._time)
        target = bound if self._magnitude >= remaining else self._time + self._direction * self._magnitude
        if target == self._time or self._magnitude < min(self._options.min_step, remaining):
            self._status = 'step_underflow'
        elif self.evaluations + 4 > self._options.evaluations:
            self._status = 'budget_exhausted'
        else:
            return target
        return None

    def _evaluate(self, time, state):
        self._attempted += 1
        return self._field(time, state)

    def apply(self, target):
        at = self._time
        result, error = propose(self._evaluate, at, target, self._state)
        measure = normalized_error(self._state, result, error, self._options)
        accepted = measure <= 1
        magnitude = next_step(abs(target - at), measure, accepted, self._options.max_step)
        self._steps.append(Step(at, target, measure, accepted))
        self._magnitude = magnitude
        if accepted:
            self._time, self._state = target, result
            if target == self._bounds[self._segment]:
                self._segment += 1
                if self._segment == len(self._bounds):
                    self._status = 'complete'

    def snapshot(self):
        return Trajectory(self._state, self._time, self._status, self.evaluations, tuple(self._steps))

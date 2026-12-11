"""A resumable RK23 trajectory with accepted-state and proposal state separate."""
from .breakpoints import checkpoints
from .control import next_step
from .rk23 import combine, stage_point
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
        self._target = None
        self._stage = 0
        self._values = []

    @property
    def evaluations(self):
        return 4 * len(self._steps)

    @property
    def attempted(self):
        return self._attempted

    @property
    def status(self):
        return self._status

    @property
    def has_partial(self):
        return self._target is not None


    @property
    def stage(self):
        return self._stage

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


    def begin(self):
        """Open a proposal and return whether it still needs field samples."""
        if self._target is None:
            target = self.proposal()
            if target is None:
                return False
            self._target, self._stage, self._values = target, 0, []
        return True

    def take_input(self):
        """Address and input of the model sample the open proposal needs next."""
        return stage_point(self._time, self._target, self._state, self._stage, self._values)

    def dispatch(self):
        """Charge and address one sample of the open proposal."""
        index = self._attempted
        self._attempted += 1
        return index, self._stage, *self.take_input()

    def feed(self, value):
        """Consume one sample reply; return True when the proposal settled."""
        assert self._target is not None and self._stage < 4, 'no sample awaits a reply'
        self._values.append(value)
        self._stage += 1
        if self._stage < 4:
            return False
        return self.settle()

    def settle(self):
        """Commit the fully sampled open proposal to the accepted state."""
        target, values = self._target, tuple(self._values)
        self._target, self._stage, self._values = None, 0, []
        result, error = combine(self._time, target, self._state, values)
        self._settle(target, result, error)
        return True

    def cancel(self):
        """Abandon the open proposal, keeping the last accepted state."""
        self._target, self._stage, self._values = None, 0, []

    def evaluate(self, time, state):
        """Evaluate the field in-process without charging a sample."""
        return self._field(time, state)

    def _settle(self, target, result, error):
        at = self._time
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

    def apply(self, target):
        """Settle a proposal by evaluating the field in-process."""
        self._target, self._stage, self._values = target, 0, []
        while self.has_partial:
            self._attempted += 1
            self.feed(self.evaluate(*self.take_input()))

    def snapshot(self):
        return Trajectory(self._state, self._time, self._status, self.evaluations, tuple(self._steps))

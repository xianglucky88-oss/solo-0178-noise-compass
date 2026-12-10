from .breakpoints import checkpoints
from .control import next_step
from .rk23 import propose
from .state import SolverOptions, Step, Trajectory
from .tolerance import normalized_error


def integrate(schedule, field, start, stop, x, options=SolverOptions()):
    t, x = start, tuple(x)
    trace, count, magnitude = [], 0, options.initial_step
    sign = 1 if stop >= start else -1
    for bound in checkpoints(schedule, start, stop):
        while t != bound:
            remaining = abs(bound - t)
            proposed = bound if magnitude >= remaining else t + sign * magnitude
            if proposed == t or magnitude < min(options.min_step, remaining):
                return Trajectory(x, t, 'step_underflow', count, tuple(trace))
            if count + 4 > options.evaluations:
                return Trajectory(x, t, 'budget_exhausted', count, tuple(trace))
            y, error = propose(field, t, proposed, x)
            count += 4
            measure = normalized_error(x, y, error, options)
            accepted = measure <= 1
            trace.append(Step(t, proposed, measure, accepted))
            if accepted:
                x, t = y, proposed
            magnitude = next_step(abs(proposed - trace[-1].at), measure, accepted, options.max_step)
    return Trajectory(x, t, 'complete', count, tuple(trace))

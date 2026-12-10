from .sampling import transport
from .discrepancy import max_error
from .state import SolverOptions
from .vector import vector


def roundtrip(schedule, score, x, first, second, options=SolverOptions()):
    x = vector(x)
    forward = transport(schedule, score, x, first, second, options)
    if forward.status != 'complete':
        return forward, None, None
    reverse = transport(schedule, score, forward.state, second, first, options)
    return forward, reverse, max_error(x, reverse.state) if reverse.status == 'complete' else None

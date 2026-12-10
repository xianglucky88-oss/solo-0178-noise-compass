from .field import probability_field
from .integration import integrate
from .state import SolverOptions
from .vector import vector


def transport(schedule, score, x, start, stop, options=SolverOptions()):
    return integrate(schedule, probability_field(schedule, score), start, stop, vector(x), options)

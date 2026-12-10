from dataclasses import dataclass
from .field import extended_field
from .integration import integrate
from .state import SolverOptions, Trajectory
from .vector import vector


@dataclass(frozen=True)
class Density:
    value: float | None
    path: Trajectory


def likelihood(schedule, differential, terminal_logpdf, x, start, stop, options=SolverOptions()):
    path = integrate(schedule, extended_field(schedule, differential),
                     start, stop, (*vector(x), 0.0), options)
    return density_result(path, terminal_logpdf)


def density_result(path, terminal_logpdf):
    value = terminal_logpdf(path.state[:-1]) - path.state[-1] if path.status == 'complete' else None
    return Density(value, path)

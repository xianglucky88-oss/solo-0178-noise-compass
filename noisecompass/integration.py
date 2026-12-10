from .adaptive_path import AdaptivePath
from .state import SolverOptions


def integrate(schedule, field, start, stop, x, options=SolverOptions()):
    path = AdaptivePath(schedule, field, start, stop, x, options)
    while (target := path.proposal()) is not None:
        path.apply(target)
    return path.snapshot()

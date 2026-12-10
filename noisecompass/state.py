from dataclasses import dataclass
from math import isfinite


@dataclass(frozen=True)
class SolverOptions:
    atol: float = 1e-7
    rtol: float = 1e-6
    initial_step: float = 0.08
    max_step: float = 0.2
    min_step: float = 1e-10
    evaluations: int = 10_000

    def __post_init__(self):
        values = (self.atol, self.rtol, self.initial_step, self.max_step, self.min_step)
        if (any(not isfinite(v) or v <= 0 for v in values)
                or not self.min_step <= self.initial_step <= self.max_step
                or type(self.evaluations) is not int or not 0 <= self.evaluations <= 100_000):
            raise ValueError('invalid ODE bounds')


@dataclass(frozen=True)
class Step:
    at: float
    target: float
    error: float
    accepted: bool


@dataclass(frozen=True)
class Trajectory:
    state: tuple
    time: float
    status: str
    evaluations: int
    steps: tuple[Step, ...]

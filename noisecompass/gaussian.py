from dataclasses import dataclass
from math import fsum, log, pi
from .vector import vector


@dataclass(frozen=True)
class Gaussian:
    mean: tuple[float, ...]
    variance: tuple[float, ...]

    def __post_init__(self):
        mean = vector(self.mean)
        variance = vector(self.variance, len(mean))
        if any(not 1e-8 <= v <= 1e8 for v in variance):
            raise ValueError('unsupported Gaussian variance')
        object.__setattr__(self, 'mean', mean)
        object.__setattr__(self, 'variance', variance)

    def logpdf(self, x):
        x = vector(x, len(self.mean))
        return -0.5 * fsum(log(2 * pi * v) + (a - b) ** 2 / v
                            for a, b, v in zip(x, self.mean, self.variance))

    def score(self, x):
        x = vector(x, len(self.mean))
        return tuple((b - a) / v for a, b, v in zip(x, self.mean, self.variance))

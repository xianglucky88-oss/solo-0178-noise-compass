from dataclasses import dataclass
from math import fsum, isfinite, log
from .logweights import normalize
from .gaussian_marginal import marginal


@dataclass(frozen=True)
class Mixture:
    components: tuple
    weights: tuple[float, ...]

    def __post_init__(self):
        object.__setattr__(self, 'components', tuple(self.components))
        if (not 1 <= len(self.components) <= 64 or len(self.components) != len(self.weights)
                or len({len(c.mean) for c in self.components}) != 1
                or any(not isfinite(w) or not 0 < w <= 1e100 for w in self.weights)):
            raise ValueError('invalid Gaussian mixture')
        _, scaled = normalize(tuple(map(log, self.weights)))
        if any(w == 0 for w in scaled):
            raise ValueError('mixture weights span unsupported range')
        object.__setattr__(self, 'weights', scaled)

    def conditional(self, schedule, t, x):
        submodels = tuple(marginal(schedule, t, m) for m in self.components)
        logpdf, responsibilities = normalize(tuple(log(w) + m.logpdf(x)
                                             for w, m in zip(self.weights, submodels)))
        return logpdf, submodels, responsibilities

    def logpdf(self, schedule, t, x):
        return self.conditional(schedule, t, x)[0]

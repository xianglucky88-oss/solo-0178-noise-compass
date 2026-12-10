from .gaussian import Gaussian
from .rng import draw_noise
from .sampling import transport
from .state import SolverOptions
from math import sqrt


def ensemble(schedule, score, terminal, count, seed, low, high, options=SolverOptions()):
    if not isinstance(terminal, Gaussian) or count > 128:
        raise ValueError('expected a diagonal Gaussian terminal law and at most 128 draws')
    sigma = tuple(map(sqrt, terminal.variance))
    samples = (tuple(m + s * z for m, s, z in zip(terminal.mean, sigma, noise))
               for noise in draw_noise(len(sigma), count, seed))
    return tuple(transport(schedule, score, x, high, low, options) for x in samples)

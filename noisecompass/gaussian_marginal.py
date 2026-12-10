from .coefficients import coefficients
from .gaussian import Gaussian


def marginal(schedule, t, model):
    scale, noise = coefficients(schedule, t)
    return Gaussian(tuple(scale * m for m in model.mean),
                    tuple(scale * scale * v + noise for v in model.variance))

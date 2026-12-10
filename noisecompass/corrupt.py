from math import sqrt
from .coefficients import coefficients
from .vector import vector


def corrupt(schedule, t, clean, noise):
    clean = vector(clean)
    noise = vector(noise, len(clean))
    scale, variance = coefficients(schedule, t)
    sigma = sqrt(variance)
    return tuple(scale * x + sigma * z for x, z in zip(clean, noise))

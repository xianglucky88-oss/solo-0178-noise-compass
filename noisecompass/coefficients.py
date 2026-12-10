from math import exp, expm1
from .integral import integral


def coefficients(schedule, t):
    cumul = integral(schedule, t)
    return exp(-cumul / 2), -expm1(-cumul)

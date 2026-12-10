from math import isfinite
from .rate import rate
from .vector import vector


def probability_field(schedule, score):
    def evaluate(t, x):
        value = vector(score(t, x), len(x))
        beta = rate(schedule, t)
        return tuple(-beta / 2 * (a + b) for a, b in zip(x, value))
    return evaluate


def extended_field(schedule, differential):
    def evaluate(t, state):
        x = state[:-1]
        values, divergence = differential(t, x)
        if not isfinite(divergence) or abs(divergence) > 1e200:
            raise ValueError('score divergence outside supported range')
        score = vector(values, len(x))
        beta = rate(schedule, t)
        return tuple(-beta / 2 * (a + b) for a, b in zip(x, score)) + (beta / 2 * (len(x) + divergence),)
    return evaluate

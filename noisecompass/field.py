from math import isfinite
from .rate import rate
from .vector import vector


def probability_value(schedule, t, x, score):
    """Probability-flow field value from a model's raw score output."""
    value = vector(score, len(x))
    beta = rate(schedule, t)
    return tuple(-beta / 2 * (a + b) for a, b in zip(x, value))


def extended_value(schedule, t, x, differential):
    """Augmented field value from a model's raw score/divergence output."""
    values, divergence = differential
    if not isfinite(divergence) or abs(divergence) > 1e200:
        raise ValueError('score divergence outside supported range')
    score = vector(values, len(x))
    beta = rate(schedule, t)
    return tuple(-beta / 2 * (a + b) for a, b in zip(x, score)) + (beta / 2 * (len(x) + divergence),)


def probability_field(schedule, score):
    def evaluate(t, x):
        return probability_value(schedule, t, x, score(t, x))
    return evaluate


def extended_field(schedule, differential):
    def evaluate(t, state):
        x = state[:-1]
        return extended_value(schedule, t, x, differential(t, x))
    return evaluate

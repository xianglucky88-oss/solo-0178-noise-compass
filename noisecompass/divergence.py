from math import fsum
from .vector import vector


def finite_difference(score, relative=1e-5):
    if not 1e-9 <= relative <= 1e-2:
        raise ValueError('unsupported finite-difference scale')

    def evaluate(t, x):
        center = vector(score(t, x), len(x))
        diagonal = []
        for i, value in enumerate(x):
            step = relative * max(1, abs(value))
            plus = x[:i] + (value + step,) + x[i + 1:]
            minus = x[:i] + (value - step,) + x[i + 1:]
            hi, lo = vector(score(t, plus), len(x)), vector(score(t, minus), len(x))
            diagonal.append((hi[i] - lo[i]) / (plus[i] - minus[i]))
        return center, fsum(diagonal)
    return evaluate

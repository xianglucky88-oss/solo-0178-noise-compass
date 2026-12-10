from math import sqrt
from .gaussian_marginal import marginal
from .vector import vector


def analytic_transport(schedule, model, x, start, stop):
    a, b = marginal(schedule, start, model), marginal(schedule, stop, model)
    return tuple(mb + (v - ma) * sqrt(vb / va)
                 for v, ma, mb, va, vb in zip(vector(x, len(a.mean)), a.mean, b.mean, a.variance, b.variance))

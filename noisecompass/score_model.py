from .gaussian_marginal import marginal
from .mixture_score import mixture_statistics


def gaussian_score(model, schedule):
    def evaluate(t, x):
        density = marginal(schedule, t, model)
        return density.score(x)
    return evaluate


def gaussian_differential(model, schedule):
    def evaluate(t, x):
        density = marginal(schedule, t, model)
        return density.score(x), -sum(1 / v for v in density.variance)
    return evaluate


def mixture_differential(model, schedule):
    return lambda t, x: mixture_statistics(model, schedule, t, x)

from math import fsum


def mixture_statistics(model, schedule, t, x):
    x = tuple(x)
    _, components, weights = model.conditional(schedule, t, x)
    scores = tuple(c.score(x) for c in components)
    center = tuple(fsum(w * score[k] for w, score in zip(weights, scores)) for k in range(len(x)))
    divergence = fsum(w * ((score[k] - center[k]) ** 2 - 1 / component.variance[k])
                      for w, score, component in zip(weights, scores, components)
                      for k in range(len(x)))
    return center, divergence

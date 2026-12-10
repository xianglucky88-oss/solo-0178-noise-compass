from .vector import weighted


def propose(field, start, end, x):
    h = end - start
    k1 = field(start, x)
    k2 = field(start + h / 2, weighted(x, h, ((1 / 2, k1),)))
    k3 = field(start + 3 * h / 4, weighted(x, h, ((3 / 4, k2),)))
    applied = weighted(x, h, ((2 / 9, k1), (1 / 3, k2), (4 / 9, k3)))
    k4 = field(end, applied)
    error = tuple(h * (-5 / 72 * a + 1 / 12 * b + 1 / 9 * c - 1 / 8 * d)
                  for a, b, c, d in zip(k1, k2, k3, k4))
    return applied, error

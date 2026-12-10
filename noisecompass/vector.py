from math import isfinite, fsum


def vector(values, dimension=None):
    values = tuple(map(float, values))
    if (not 1 <= len(values) <= 64 or (dimension is not None and len(values) != dimension)
            or any(not isfinite(v) or abs(v) > 1e100 for v in values)):
        raise ValueError('unsupported finite state vector')
    return values


def weighted(state, step, parts):
    return tuple(x + step * fsum(w * term[i] for w, term in parts)
                 for i, x in enumerate(state))

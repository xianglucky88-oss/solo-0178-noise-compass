from math import isfinite


def normalized_error(x, y, errors, options):
    if not all(map(isfinite, (*y, *errors))):
        return float('inf')
    return max(abs(e) / (options.atol + options.rtol * max(abs(a), abs(b)))
               for a, b, e in zip(x, y, errors))

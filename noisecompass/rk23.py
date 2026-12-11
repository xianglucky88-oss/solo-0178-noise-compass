from .vector import weighted


def stage_point(start, end, x, stage, values):
    """Input (time, state) for one of the four RK23 field samples."""
    h = end - start
    if stage == 0:
        return start, x
    if stage == 1:
        return start + h / 2, weighted(x, h, ((1 / 2, values[0]),))
    if stage == 2:
        return start + 3 * h / 4, weighted(x, h, ((3 / 4, values[1]),))
    if stage == 3:
        applied = weighted(x, h, ((2 / 9, values[0]), (1 / 3, values[1]),
                                   (4 / 9, values[2])))
        return end, applied
    raise ValueError('unsupported RK stage')


def combine(start, end, x, values):
    """Turn the four sampled field values into the step result and error."""
    h = end - start
    k1, k2, k3, k4 = values
    applied = weighted(x, h, ((2 / 9, k1), (1 / 3, k2), (4 / 9, k3)))
    error = tuple(h * (-5 / 72 * a + 1 / 12 * b + 1 / 9 * c - 1 / 8 * d)
                  for a, b, c, d in zip(k1, k2, k3, k4))
    return applied, error


def propose(field, start, end, x):
    values = [field(*stage_point(start, end, x, stage, values))
              for stage in range(4)]
    return combine(start, end, x, values)

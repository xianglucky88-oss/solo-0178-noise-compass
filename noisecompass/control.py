def next_step(step, measure, accepted, max_step):
    factor = 5.0 if measure == 0 else 0.9 * measure ** (-1 / 3)
    return min(max_step, step * max(0.2, min(5.0 if accepted else 0.9, factor)))

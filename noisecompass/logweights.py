from math import exp, fsum, log


def normalize(log_values):
    center = max(log_values)
    values = tuple(exp(x - center) for x in log_values)
    total = fsum(values)
    return center + log(total), tuple(x / total for x in values)

"""Empirical moments over the actual claim records.

Means and variances use the samples whose reading at the queried time has been
claimed. Cross-time covariance uses only samples whose readings at both times
have been claimed, and the companion means are computed over that same common
sample set so every reported quantity shares one denominator. The denominator
is the number of participating samples; when no sample participates a zero
sample count is reported and no moment values are fabricated.
"""
from math import fsum


def empirical_marginal(records, time):
    """Records maps sample number -> {time: state tuple}."""
    rows = tuple(values[time] for values in records.values() if time in values)
    count = len(rows)
    if count == 0:
        return {'samples': 0, 'mean': None, 'variance': None}
    dimension = len(rows[0])
    mean = tuple(fsum(row[k] for row in rows) / count for k in range(dimension))
    variance = tuple(
        fsum((row[k] - mean[k]) ** 2 for row in rows) / count
        for k in range(dimension))
    return {'samples': count, 'mean': mean, 'variance': variance}


def empirical_covariance(records, left, right):
    rows = tuple((values[left], values[right])
                 for values in records.values() if left in values and right in values)
    count = len(rows)
    if count == 0:
        return {'samples': 0, 'left_mean': None, 'right_mean': None,
                'covariance': None}
    dimension = len(rows[0][0])
    left_mean = tuple(fsum(pair[0][k] for pair in rows) / count
                      for k in range(dimension))
    right_mean = tuple(fsum(pair[1][k] for pair in rows) / count
                       for k in range(dimension))
    covariance = tuple(
        fsum((pair[0][k] - left_mean[k]) * (pair[1][k] - right_mean[k])
             for pair in rows) / count
        for k in range(dimension))
    return {'samples': count, 'left_mean': left_mean,
            'right_mean': right_mean, 'covariance': covariance}

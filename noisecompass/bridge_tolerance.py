"""Numerical tolerance used for deterministic bridge bookkeeping.

The bound is one part per billion of the larger of the reference magnitude and
one, so near-zero references still carry a finite absolute tolerance. This
bound is for reproducing the same deterministic quantities (re-claims, batch
splits and centralized re-computation); it is deliberately not a sampling
frequency error bar for the random bridge.
"""

NUMERICAL_PPB = 1e-9


def numerical_bound(reference):
    return NUMERICAL_PPB * max(abs(reference), 1.0)


def within_numerical_bound(actual, reference):
    return abs(actual - reference) <= numerical_bound(reference)

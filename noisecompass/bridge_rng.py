"""Deterministic, addressable Gaussian draws for conditional bridge paths.

Every random variate of a bridge sample is reached through a stable textual
address derived from the job seed, the sample number and the variate's role.
The order in which a path is claimed therefore never changes a draw: claiming
a later segment first, splitting claims into batches or re-claiming an already
delivered reading all resolve to the same underlying standard normal.
"""
from hashlib import sha256
from random import Random


def _stream(seed, sample, role, index):
    tag = ('noisecompass.bridge|seed=%r|sample=%d|role=%s|index=%d'
           % (seed, sample, role, index)).encode('utf-8')
    digest = sha256(tag).digest()
    return Random(int.from_bytes(digest, 'big'))


def gaussian_draw(seed, sample, role, index):
    """One reproducible standard normal addressed by (seed, sample, role, index)."""
    return _stream(seed, sample, role, index).gauss(0.0, 1.0)


def categorical_draw(seed, sample, role, probabilities):
    """One reproducible categorical label addressed by (seed, sample, role)."""
    uniform = _stream(seed, sample, role, 0).random()
    cumulative = 0.0
    for label, probability in enumerate(probabilities):
        cumulative += probability
        if uniform < cumulative:
            return label
    return len(probabilities) - 1

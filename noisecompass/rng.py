from random import Random


def draw_noise(dimension, count, seed):
    if (type(dimension) is not int or not 1 <= dimension <= 64
            or type(count) is not int or not 0 <= count <= 10_000):
        raise ValueError('unsupported draw size')
    rng = Random(seed)
    return tuple(tuple(rng.gauss(0, 1) for _ in range(dimension)) for _ in range(count))

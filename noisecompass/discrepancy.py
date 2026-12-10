def max_error(a, b):
    if len(a) != len(b):
        raise ValueError('result shape mismatch')
    return max((abs(x - y) for x, y in zip(a, b)), default=0.0)

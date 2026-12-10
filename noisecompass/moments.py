from math import fsum


def ensemble_moments(paths):
    paths = tuple(paths)
    complete = tuple(p for p in paths if p.status == 'complete')
    if len(complete) < 2:
        raise ValueError('two complete samples are required')
    columns = tuple(zip(*(p.state for p in complete)))
    if any(len(p.state) != len(columns) for p in complete):
        raise ValueError('sample dimensions differ')
    means = tuple(fsum(col) / len(col) for col in columns)
    variance = tuple(fsum((v - m) ** 2 for v in col) / (len(col) - 1)
                     for col, m in zip(columns, means))
    return {'complete': len(complete), 'failed': len(paths) - len(complete),
            'mean': means, 'variance': variance}

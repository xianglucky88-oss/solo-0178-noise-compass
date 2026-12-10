from .sampling import transport
from .discrepancy import max_error
from .vector import vector


def convergence(schedule, score, x, start, stop, options, reference):
    x, reference = vector(x), tuple(reference)
    reports = []
    for config in options:
        path = transport(schedule, score, x, start, stop, config)
        reports.append({'status': path.status, 'evaluations': path.evaluations,
                        'error': max_error(path.state, reference) if path.status == 'complete' else None})
    return tuple(reports)

"""Check whether accepted and rejected proposals reconcile to a trajectory."""


def audit_trace(path, start, stop):
    low, high = sorted((start, stop))
    current = start
    accepted = rejected = 0
    for step in path.steps:
        if (step.at != current or not low <= step.target <= high
                or (step.target - current) * (stop - start) <= 0
                or step.accepted != (step.error <= 1)):
            raise ValueError('inconsistent trajectory proposal')
        if step.accepted:
            current = step.target
            accepted += 1
        else:
            rejected += 1
    if (current != path.time or path.evaluations != 4 * (accepted + rejected)
            or (path.status == 'complete') != (current == stop)):
        raise ValueError('trajectory summary disagrees with its proposals')
    return accepted, rejected

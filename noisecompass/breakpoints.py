def checkpoints(schedule, start, stop):
    schedule.segment(start)
    schedule.segment(stop)
    if start == stop:
        return ()
    inside = tuple(t for t in schedule.times if min(start, stop) < t < max(start, stop))
    return (inside if stop > start else inside[::-1]) + (stop,)

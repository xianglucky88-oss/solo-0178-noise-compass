from .rate import rate


def integral(schedule, t):
    i = schedule.segment(t)
    return schedule.cumulative[i] + ((t - schedule.times[i]) * (schedule.rates[i] + rate(schedule, t)) / 2)

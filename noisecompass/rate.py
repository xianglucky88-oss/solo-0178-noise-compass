def rate(schedule, t):
    i = schedule.segment(t)
    a, b = schedule.times[i:i + 2]
    left, right = schedule.rates[i:i + 2]
    return left + (right - left) * (t - a) / (b - a)

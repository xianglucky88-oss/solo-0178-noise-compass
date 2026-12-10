from dataclasses import dataclass, field
from math import isfinite
from bisect import bisect_right


@dataclass(frozen=True)
class Schedule:
    times: tuple[float, ...]
    rates: tuple[float, ...]
    cumulative: tuple[float, ...] = field(init=False)

    def __post_init__(self):
        object.__setattr__(self, 'times', tuple(self.times))
        object.__setattr__(self, 'rates', tuple(self.rates))
        if (not 2 <= len(self.times) <= 256 or len(self.rates) != len(self.times)
                or self.times[0] != 0 or self.times[-1] > 10
                or any(not isfinite(t) for t in self.times)
                or any(b <= a for a, b in zip(self.times, self.times[1:]))
                or any(not 0 < r <= 100 for r in self.rates)):
            raise ValueError('rate schedule requires increasing knots and positive rates')
        prefix = [0.0]
        for a, b, x, y in zip(self.times, self.times[1:], self.rates, self.rates[1:]):
            prefix.append(prefix[-1] + (b - a) * (x + y) / 2)
        if prefix[-1] > 80:
            raise ValueError('integrated rate exceeds supported range')
        object.__setattr__(self, 'cumulative', tuple(prefix))

    def segment(self, t):
        if not self.times[0] <= t <= self.times[-1]:
            raise ValueError('time outside schedule')
        return min(len(self.times) - 2, bisect_right(self.times, t) - 1)

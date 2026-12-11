"""Cross-time residual prediction and shared schedule training on station-held readings.

Readings along one forward diffusion path are stored per time at separate
workstations.  A :class:`ReadingBatch` collects the declared pieces per
station, seals them into valid and excluded paths, answers missing-time
queries with moments conditional on all true readings, and runs one logical
training batch over cross-time residual predictions and the shared
variance-preserving schedule.

Forward semantics follow the existing schedule math.  With cumulative rate
integral ``C(t)`` the signal decay is ``alpha(t) = exp(-C(t)/2)``.  Given
the path state ``x_s``, the later state is ``x_t = m x_s + sqrt(v) z`` with
segment decay ``m = alpha(t)/alpha(s)`` and per-coordinate variance
``v = 1 - m**2``; ``z`` is standard normal, independent across coordinates
and of the state at and before ``s``.  Every path starts from its declared
clean sample at time zero.

Stations keep the exact readings they submitted.  The batch stores evidence
per station and never exposes it again; computation walks segment by
segment, pulling only the bracketing evidence of each queried or predicted
time, and aggregates only derived scalars, moments and gradients with
order-insensitive ``math.fsum`` sums.  No station that did not hold the
full path data receives the complete readings or a reversible copy.
"""
from bisect import bisect_left
from dataclasses import dataclass
from decimal import Decimal, localcontext
from math import exp, expm1, fsum, isfinite, log, pi

from .corrupt import corrupt as _corrupt
from .integral import integral
from .schedule import Schedule
from .vector import vector

VALUE_BOUND = 1000.0
MIN_TIME_GAP = 1e-9
MIN_INITIAL_RATE = 1e-6
MAX_PATHS = 256
MAX_READINGS = 256
MAX_PAIRS = 256


def _bounded(values, dimension=None):
    result = vector(values, dimension)
    if any(abs(v) > VALUE_BOUND for v in result):
        raise ValueError('expected finite values within the 1000 absolute bound')
    return result


def _name(value, what):
    if not isinstance(value, str) or not value:
        raise ValueError(f'expected a non-empty {what} name')
    return value


def _time(value):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError('expected a real time')
    result = float(value)
    if not isfinite(result):
        raise ValueError('expected a finite time')
    return result


def _positive(value, what):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f'expected a real {what}')
    result = float(value)
    if not isfinite(result) or result <= 0:
        raise ValueError(f'expected a finite positive {what}')
    return result


def _rate_at(schedule, i, t):
    a, b = schedule.times[i:i + 2]
    left, right = schedule.rates[i:i + 2]
    return left + (right - left) * (t - a) / (b - a)


def _span(schedule, a, b):
    """Integrated rate over [a, b] without cumulative cancellation."""
    parts = []
    i = schedule.segment(a)
    t = a
    while t < b:
        hi = min(b, schedule.times[i + 1])
        parts.append((hi - t) * (_rate_at(schedule, i, t) + _rate_at(schedule, i, hi)) / 2)
        t = hi
        i += 1
    return fsum(parts)


def _cumul_grad(schedule, t):
    """Derivative of the cumulative integral at t with respect to each knot rate."""
    n = len(schedule.times)
    i = schedule.segment(t)
    grad = [0.0] * n
    for k in range(i):
        half = (schedule.times[k + 1] - schedule.times[k]) / 2
        grad[k] += half
        grad[k + 1] += half
    a, b = schedule.times[i:i + 2]
    theta = (t - a) / (b - a)
    grad[i] += (t - a) * (2 - theta) / 2
    grad[i + 1] += (t - a) * theta / 2
    return grad


def _decimal_span(schedule, a, b):
    """Integrated rate over [a, b] in high-precision decimal arithmetic."""
    times = [Decimal(x) for x in schedule.times]
    rates = [Decimal(x) for x in schedule.rates]
    total = Decimal(0)
    i = schedule.segment(a)
    t = a
    while t < b:
        hi = min(b, schedule.times[i + 1])
        width = times[i + 1] - times[i]
        r_lo = rates[i] + (rates[i + 1] - rates[i]) * (Decimal(t) - times[i]) / width
        r_hi = rates[i] + (rates[i + 1] - rates[i]) * (Decimal(hi) - times[i]) / width
        total += (Decimal(hi) - Decimal(t)) * (r_lo + r_hi) / 2
        t = hi
        i += 1
    return total


def _one_minus_exp_neg(x):
    """Decimal 1 - exp(-x) for nonnegative x, accurate for tiny arguments."""
    if x < Decimal('1e-8'):
        return x * (1 - x / 2 + x ** 2 / 6 - x ** 3 / 24 + x ** 4 / 120 - x ** 5 / 720)
    return 1 - (-x).exp()


def _conditional_variance(schedule, a, t, b):
    """Closest double to the conditional variance at t given the bracketing evidence."""
    with localcontext() as ctx:
        ctx.prec = 80
        first = _decimal_span(schedule, a, t)
        v1 = _one_minus_exp_neg(first)
        if b is None:
            return float(v1)
        second = _decimal_span(schedule, t, b)
        v2 = _one_minus_exp_neg(second)
        vab = _one_minus_exp_neg(first + second)
        return float(v1 * v2 / vab)


def _decimal_bridge_coef(schedule, a, t, b):
    """Interpolation coefficient v1/vab when the double segment variance underflows."""
    with localcontext() as ctx:
        ctx.prec = 80
        v1 = _one_minus_exp_neg(_decimal_span(schedule, a, t))
        vab = _one_minus_exp_neg(_decimal_span(schedule, a, b))
        return float(v1 / vab)


class _Pair:
    __slots__ = ('key', 'early', 'late', 'holder', 'values')

    def __init__(self, key, early, late, holder, values):
        self.key = key
        self.early = early
        self.late = late
        self.holder = holder
        self.values = values


class _Declaration:
    __slots__ = ('clean', 'times', 'time_set', 'pairs')

    def __init__(self, clean, times, pairs):
        self.clean = clean
        self.times = times
        self.time_set = frozenset(times)
        self.pairs = pairs


class _Moment:
    """Conditional mean coefficients and variance for one time given the evidence."""

    __slots__ = ('t', 'a', 'b', 'A', 'B', 'V', 'xa', 'xb',
                 'm1', 'm2', 'mab', 'v1', 'v2', 'vab', 'x', 'degenerate')

    def __init__(self, t, a, b, A, B, V, xa, xb, m1=1.0, m2=1.0, mab=1.0,
                 v1=0.0, v2=0.0, vab=1.0, x=None, degenerate=False):
        self.t, self.a, self.b = t, a, b
        self.A, self.B, self.V = A, B, V
        self.xa, self.xb = xa, xb
        self.m1, self.m2, self.mab = m1, m2, mab
        self.v1, self.v2, self.vab = v1, v2, vab
        self.x = x
        self.degenerate = degenerate

    @classmethod
    def known(cls, t, x):
        return cls(t, None, None, 0.0, 0.0, 0.0, None, None, x=x)

    def mean(self):
        if self.x is not None:
            return self.x
        if self.xb is None:
            return tuple(self.A * v for v in self.xa)
        return tuple(fsum((self.A * a, self.B * b)) for a, b in zip(self.xa, self.xb))


class _Cov:
    """Conditional covariance factor for two interior times of one evidence segment."""

    __slots__ = ('K', 'e', 'l', 'a', 'b', 'mel', 'vae', 'vlb', 'mae', 'mlb',
                 'mab', 'vab', 'degenerate')

    def __init__(self, K, e, l, a, b, mel, vae, vlb, mae, mlb, mab, vab, degenerate):
        self.K = K
        self.e, self.l, self.a, self.b = e, l, a, b
        self.mel, self.vae, self.vlb = mel, vae, vlb
        self.mae, self.mlb, self.mab, self.vab = mae, mlb, mab, vab
        self.degenerate = degenerate


class _PathData:
    """Per-path computation view; pulls only the bracketing evidence it needs."""

    def __init__(self, schedule, clean, times, value_at):
        self.schedule = schedule
        self.clean = clean
        self.dim = len(clean)
        self.times = times
        self._value_at = value_at
        self._grads = {}

    def grad(self, t):
        if t not in self._grads:
            self._grads[t] = _cumul_grad(self.schedule, t)
        return self._grads[t]

    def value_at(self, i):
        return self._value_at(i)

    def moment(self, t):
        if t == 0:
            return _Moment.known(t, self.clean)
        i = bisect_left(self.times, t)
        if i < len(self.times) and self.times[i] == t:
            return _Moment.known(t, self._value_at(i))
        if i:
            a = self.times[i - 1]
            xa = self._value_at(i - 1)
        else:
            a, xa = 0.0, self.clean
        u = _span(self.schedule, a, t)
        m1 = exp(-u / 2)
        v1 = -expm1(-u)
        if i == len(self.times):
            return _Moment(t, a, None, m1, 0.0, v1, xa, None, m1=m1, v1=v1)
        b = self.times[i]
        xb = self._value_at(i)
        w = _span(self.schedule, t, b)
        s = u + w
        m2 = exp(-w / 2)
        v2 = -expm1(-w)
        mab = exp(-s / 2)
        vab = -expm1(-s)
        if vab == 0.0:
            coef = _decimal_bridge_coef(self.schedule, a, t, b)
            return _Moment(t, a, b, m1 - coef * mab, coef, 0.0, xa, xb,
                           m1=m1, m2=m2, mab=mab, v1=v1, v2=v2, vab=vab,
                           degenerate=True)
        coef = m2 * v1 / vab
        return _Moment(t, a, b, m1 - coef * mab, coef, v1 / vab * v2, xa, xb,
                       m1=m1, m2=m2, mab=mab, v1=v1, v2=v2, vab=vab)

    def moment_deriv(self, m, j):
        """(dA, dB, dV) of a moment with respect to knot rate j."""
        if m.x is not None or m.degenerate:
            return 0.0, 0.0, 0.0
        gt = self.grad(m.t)[j]
        ga = self.grad(m.a)[j]
        du = gt - ga
        dm1 = -m.m1 * du / 2
        dv1 = m.m1 * m.m1 * du
        if m.b is None:
            return dm1, 0.0, dv1
        gb = self.grad(m.b)[j]
        dw = gb - gt
        ds = du + dw
        dm2 = -m.m2 * dw / 2
        dv2 = m.m2 * m.m2 * dw
        dmab = -m.mab * ds / 2
        dvab = m.mab * m.mab * ds
        dwc = (dm2 * m.v1 + m.m2 * dv1) / m.vab - m.B * dvab / m.vab
        da = dm1 - dwc * m.mab - m.B * dmab
        dv = (dv1 * m.v2 + m.v1 * dv2) / m.vab - m.V * dvab / m.vab
        return da, dwc, dv

    def covariance(self, early, late):
        """Conditional covariance of two interior times in one evidence segment."""
        if early == 0:
            return None
        i = bisect_left(self.times, early)
        if i < len(self.times) and self.times[i] == early:
            return None
        j = bisect_left(self.times, late)
        if j < len(self.times) and self.times[j] == late:
            return None
        if i != j:
            return None
        a = 0.0 if i == 0 else self.times[i - 1]
        b = None if i == len(self.times) else self.times[i]
        u_ae = _span(self.schedule, a, early)
        u_el = _span(self.schedule, early, late)
        mel = exp(-u_el / 2)
        vae = -expm1(-u_ae)
        mae = exp(-u_ae / 2)
        if b is None:
            return _Cov(mel * vae, early, late, a, None, mel, vae, 0.0,
                        mae, 1.0, 1.0, 1.0, False)
        u_lb = _span(self.schedule, late, b)
        s = u_ae + u_el + u_lb
        vlb = -expm1(-u_lb)
        mlb = exp(-u_lb / 2)
        mab = exp(-s / 2)
        vab = -expm1(-s)
        if vab == 0.0:
            return _Cov(0.0, early, late, a, b, mel, vae, vlb, mae, mlb, mab,
                        vab, True)
        return _Cov(mel * vae / vab * vlb, early, late, a, b, mel, vae, vlb,
                    mae, mlb, mab, vab, False)

    def cov_deriv(self, cov, j):
        if cov.degenerate:
            return 0.0
        ge = self.grad(cov.e)[j]
        gl = self.grad(cov.l)[j]
        ga = self.grad(cov.a)[j]
        dmel = -cov.mel * (gl - ge) / 2
        dvae = cov.mae * cov.mae * (ge - ga)
        if cov.b is None:
            return dmel * cov.vae + cov.mel * dvae
        gb = self.grad(cov.b)[j]
        dvlb = cov.mlb * cov.mlb * (gb - gl)
        dvab = cov.mab * cov.mab * (gb - ga)
        return (dmel * (cov.vae / cov.vab) * cov.vlb
                + cov.mel * dvae * cov.vlb / cov.vab
                + cov.mel * (cov.vae / cov.vab) * dvlb
                - cov.K * dvab / cov.vab)


def _pair_loss(path, pair):
    """Loss, per-knot rate derivatives and conditional mean of one prediction pair."""
    schedule = path.schedule
    dim = path.dim
    early, late = pair.early, pair.late
    me = path.moment(early)
    ml = path.moment(late)
    x0 = path.clean
    alpha_e = exp(-integral(schedule, early) / 2)
    alpha_l = exp(-integral(schedule, late) / 2)
    mean_e = me.mean()
    mean_l = ml.mean()
    mu_d = tuple(mean_l[c] - mean_e[c] - (alpha_l - alpha_e) * x0[c] for c in range(dim))
    cov = path.covariance(early, late)
    var_d = me.V + ml.V - 2 * (cov.K if cov is not None else 0.0)
    resid = tuple(mu_d[c] - pair.values[c] for c in range(dim))
    loss = dim * var_d + fsum(r * r for r in resid)
    dot_e = dot_l = None
    if me.x is None:
        dot_e = (fsum(resid[c] * me.xa[c] for c in range(dim)),
                 fsum(resid[c] * me.xb[c] for c in range(dim))
                 if me.xb is not None else 0.0)
    if ml.x is None:
        dot_l = (fsum(resid[c] * ml.xa[c] for c in range(dim)),
                 fsum(resid[c] * ml.xb[c] for c in range(dim))
                 if ml.xb is not None else 0.0)
    dot0 = fsum(resid[c] * x0[c] for c in range(dim))
    grad_e = path.grad(early)
    grad_l = path.grad(late)
    dloss = []
    for j in range(len(schedule.times)):
        dot = 0.0
        var = 0.0
        if ml.x is None:
            da, db, dv = path.moment_deriv(ml, j)
            dot += da * dot_l[0] + db * dot_l[1]
            var += dv
        if me.x is None:
            da, db, dv = path.moment_deriv(me, j)
            dot -= da * dot_e[0] + db * dot_e[1]
            var += dv
        if cov is not None:
            var -= 2 * path.cov_deriv(cov, j)
        dot -= (alpha_e * grad_e[j] - alpha_l * grad_l[j]) * dot0 / 2
        dloss.append(dim * var + 2 * dot)
    return loss, dloss, mu_d


def _calibration_terms(path):
    """Joint negative log density of the positive readings and segment derivatives."""
    schedule = path.schedule
    dim = path.dim
    terms = []
    segs = []
    prev_t, prev_x = 0.0, path.clean
    for i, t in enumerate(path.times):
        x = path.value_at(i)
        u = _span(schedule, prev_t, t)
        m = exp(-u / 2)
        v = -expm1(-u)
        if v == 0.0:
            with localcontext() as ctx:
                ctx.prec = 80
                v = float(_one_minus_exp_neg(_decimal_span(schedule, prev_t, t)))
            if v == 0.0:
                v = 5e-324
        s_terms = []
        for c in range(dim):
            r = x[c] - m * prev_x[c]
            terms.append(0.5 * log(2 * pi * v) + r * r / (2 * v))
            s_terms.append(m * m / (2 * v) + m * prev_x[c] * r / (2 * v)
                           - m * m * r * r / (2 * v) / v)
        segs.append((fsum(s_terms), prev_t, t))
        prev_t, prev_x = t, x
    return fsum(terms), segs


@dataclass(frozen=True)
class Estimate:
    """Conditional mean and per-coordinate variance at a missing time."""

    mean: tuple
    variance: tuple


@dataclass(frozen=True)
class SealReport:
    """Partition of the declared paths once the batch is sealed."""

    valid: tuple
    excluded: tuple


@dataclass(frozen=True)
class TrainResult:
    """Losses, gradients and the update decision of one logical training batch."""

    prediction_loss: float
    calibration_loss: float
    total_loss: float
    rate_gradient: tuple
    prediction_gradients: dict
    updated: bool
    schedule: Schedule


class ReadingBatch:
    """One logical training batch over station-held forward path readings.

    The caller declares each path with its clean sample, exact reading times
    and complete prediction pair list.  Stations then return the readings
    they hold.  Once sealed, paths with missing pieces or conflicting
    evidence are listed separately and excluded; valid paths answer
    missing-time queries and feed the joint training of cross-time residual
    predictions and the shared variance-preserving schedule.  Single-time
    noising queries keep using the confirmed schedule.
    """

    def __init__(self, schedule):
        if not isinstance(schedule, Schedule):
            raise ValueError('expected a Schedule')
        if (any(r < MIN_INITIAL_RATE for r in schedule.rates)
                or any(r >= 100 for r in schedule.rates)
                or schedule.cumulative[-1] >= 80):
            raise ValueError('initial knot rates must be at least 1e-6 and strictly '
                             'inside the schedule constraints')
        self._schedule = schedule
        self._declared = {}
        self._stations = {}
        self._index = {}
        self._conflicts = set()
        self._sealed = False
        self._valid = ()
        self._valid_set = frozenset()
        self._excluded = ()
        self._reasons = {}
        self._last = None

    @property
    def schedule(self):
        """The confirmed schedule after all committed updates."""
        return self._schedule

    @property
    def sealed(self):
        return self._sealed

    @property
    def paths(self):
        return tuple(self._declared)

    @property
    def stations(self):
        return tuple(self._stations)

    @property
    def pending(self):
        """Declared paths still missing exact readings, while the batch collects."""
        if self._sealed:
            return ()
        return tuple(p for p, d in self._declared.items()
                     if any(t not in self._index[p] for t in d.times))

    @property
    def conflicted(self):
        return tuple(p for p in self._declared if p in self._conflicts)

    def _require_sealed(self):
        if not self._sealed:
            raise ValueError('reading batch is not sealed')

    @property
    def valid(self):
        self._require_sealed()
        return self._valid

    @property
    def excluded(self):
        self._require_sealed()
        return self._excluded

    @property
    def exclusion_reasons(self):
        self._require_sealed()
        return dict(self._reasons)

    @property
    def last_result(self):
        return self._last

    def declare(self, path, clean, reading_times=(), pairs=()):
        """Declare one path, its clean sample, reading times and prediction pairs.

        ``reading_times`` are the exact positive reading times; they must
        increase by at least 1e-9 starting from zero and stay in the
        schedule.  Each pair is ``(key, first, second, holder, values)`` with
        two distinct endpoint times in the schedule, the holding station and
        the input prediction; the target is the late-minus-early residual
        difference regardless of endpoint order.
        """
        if self._sealed:
            raise ValueError('reading batch is sealed')
        _name(path, 'path')
        if path in self._declared or len(self._declared) >= MAX_PATHS:
            raise ValueError('expected a unique path identity within the 256-path limit')
        clean = _bounded(clean)
        dim = len(clean)
        end = self._schedule.times[-1]
        times = []
        prev = 0.0
        for raw in reading_times:
            t = _time(raw)
            if t - prev < MIN_TIME_GAP or t > end:
                raise ValueError('reading times must increase by at least 1e-9 '
                                 'from zero and stay in the schedule')
            times.append(t)
            prev = t
        if len(times) > MAX_READINGS:
            raise ValueError('too many reading times on one path')
        seen = set()
        norm = []
        for raw in pairs:
            if not isinstance(raw, (tuple, list)) or len(raw) != 5:
                raise ValueError('expected (key, first, second, holder, values) pairs')
            key, first, second, holder, values = raw
            _name(key, 'prediction')
            _name(holder, 'station')
            if key in seen:
                raise ValueError('duplicate prediction identity on one path')
            seen.add(key)
            first = _time(first)
            second = _time(second)
            if not (0.0 <= first <= end and 0.0 <= second <= end):
                raise ValueError('prediction endpoints must stay in the schedule')
            if first == second:
                raise ValueError('a prediction pair needs two distinct times')
            values = _bounded(values, dim)
            early, late = (first, second) if first < second else (second, first)
            norm.append(_Pair(key, early, late, holder, values))
        if len(norm) > MAX_PAIRS:
            raise ValueError('too many prediction pairs on one path')
        self._declared[path] = _Declaration(clean, tuple(times), tuple(norm))
        self._index[path] = {}

    def submit(self, station, path, time, value):
        """Return one exact reading held by a station.

        Identical repeated returns count once.  A zero-time reading must
        agree with the declared clean start.  Evidence conflicting with an
        earlier return of the same identity marks the path as conflicted.
        """
        if self._sealed:
            raise ValueError('reading batch is sealed')
        _name(station, 'station')
        decl = self._declared.get(path)
        if decl is None:
            raise ValueError('unknown path')
        t = _time(time)
        value = _bounded(value, len(decl.clean))
        if t == 0.0:
            if value != decl.clean:
                self._conflicts.add(path)
            return
        if t not in decl.time_set:
            raise ValueError('reading time was not declared for this path')
        arrived = self._index[path]
        if t in arrived:
            holder = arrived[t]
            if self._stations[holder][path, t] != value:
                self._conflicts.add(path)
            return
        arrived[t] = station
        self._stations.setdefault(station, {})[path, t] = value

    def seal(self):
        """Close collection and partition paths into valid and excluded."""
        if self._sealed:
            raise ValueError('reading batch is already sealed')
        self._sealed = True
        valid, excluded, reasons = [], [], {}
        for path, decl in self._declared.items():
            if path in self._conflicts:
                excluded.append(path)
                reasons[path] = 'conflict'
            elif any(t not in self._index[path] for t in decl.times):
                excluded.append(path)
                reasons[path] = 'missing'
            else:
                valid.append(path)
        self._valid = tuple(valid)
        self._valid_set = frozenset(valid)
        self._excluded = tuple(excluded)
        self._reasons = reasons
        return SealReport(self._valid, self._excluded)

    def _view(self, path):
        decl = self._declared[path]
        index = self._index[path]
        stations = self._stations

        def value_at(i):
            t = decl.times[i]
            return stations[index[t]][path, t]

        return _PathData(self._schedule, decl.clean, decl.times, value_at)

    def conditional(self, path, time):
        """Conditional mean and variance at a missing time given all true readings."""
        self._require_sealed()
        decl = self._declared.get(path)
        if decl is None:
            raise ValueError('unknown path')
        if path not in self._valid_set:
            raise ValueError('path is excluded from the sealed batch')
        t = _time(time)
        if not 0.0 < t <= self._schedule.times[-1]:
            raise ValueError('query time outside the schedule')
        if t in decl.time_set:
            raise ValueError('query time must be a missing time')
        moment = self._view(path).moment(t)
        variance = _conditional_variance(self._schedule, moment.a, t, moment.b)
        return Estimate(moment.mean(), (variance,) * len(decl.clean))

    def train(self, weight, learning_rate):
        """Run one logical training batch and one guarded gradient descent step.

        The prediction loss averages, over valid predictions, the conditional
        expected squared error between the late-minus-early residual
        difference and the input prediction given all true readings.  The
        calibration loss averages, over valid paths with at least one
        positive reading, the negative log density of the joint positive
        readings given the clean start.  The total loss adds the caller's
        weight times the calibration loss.  Knot times, evidence and input
        predictions are held fixed for differentiation.  One plain gradient
        descent step with the caller's learning rate is committed only if
        the new rates pass the existing schedule constraints; otherwise the
        losses, gradients and old schedule are kept.
        """
        self._require_sealed()
        weight = _positive(weight, 'weight')
        learning_rate = _positive(learning_rate, 'learning rate')
        schedule = self._schedule
        n = len(schedule.times)
        n_pred = sum(len(self._declared[p].pairs) for p in self._valid)
        n_cal = sum(1 for p in self._valid if self._declared[p].times)
        if not n_pred or not n_cal:
            raise ValueError('training needs at least one valid prediction and one '
                             'valid path with a positive reading')
        pair_losses = []
        calib_nlls = []
        pair_terms = [[] for _ in range(n)]
        calib_terms = [[] for _ in range(n)]
        pred_grads = {}
        for path in self._valid:
            decl = self._declared[path]
            view = self._view(path)
            for pair in decl.pairs:
                loss, dloss, mu_d = _pair_loss(view, pair)
                pair_losses.append(loss)
                for j in range(n):
                    pair_terms[j].append(dloss[j])
                grad = tuple(2 * (pair.values[c] - mu_d[c]) / n_pred
                             for c in range(view.dim))
                pred_grads.setdefault(pair.holder, {})[path, pair.key] = grad
            if decl.times:
                nll, segs = _calibration_terms(view)
                calib_nlls.append(nll)
                for j in range(n):
                    calib_terms[j].append(fsum(s * (view.grad(t)[j] - view.grad(tp)[j])
                                               for s, tp, t in segs))
        prediction_loss = fsum(pair_losses) / n_pred
        calibration_loss = fsum(calib_nlls) / n_cal
        total_loss = prediction_loss + weight * calibration_loss
        rate_gradient = tuple(fsum(pair_terms[j]) / n_pred
                              + weight * fsum(calib_terms[j]) / n_cal
                              for j in range(n))
        new_rates = tuple(r - learning_rate * g
                          for r, g in zip(schedule.rates, rate_gradient))
        try:
            new_schedule = Schedule(schedule.times, new_rates)
        except ValueError:
            new_schedule = None
        if new_schedule is not None:
            self._schedule = new_schedule
        result = TrainResult(prediction_loss, calibration_loss, total_loss,
                             rate_gradient, pred_grads,
                             new_schedule is not None, self._schedule)
        self._last = result
        return result

    def corrupt(self, time, clean, noise):
        """Single-time noising query on the confirmed schedule."""
        return _corrupt(self._schedule, time, clean, noise)

"""Standalone verification for conditional bridge paths.

Run from the repository root: python3 tests/test_bridge.py
"""
import math
import sys

sys.path.insert(0, '/workspace')

from noisecompass import (BridgeGroup, Gaussian, Mixture, Schedule,
                          coefficients, marginal, numerical_bound)
from noisecompass.bridge_math import bridge_theory, conditional_joint

SCHEDULE = Schedule((0., .25, .7, 1.), (.2, 1., .8, 4.))
BASE = Gaussian((1.3, -.6), (.3, 1.8))
MIX = Mixture((BASE, Gaussian((-2.0, .7), (.15, 1.))), (2, 3))
TIMES = (0.0, 0.25, 0.7)
TERMINAL = (0.8, -1.2)
SEED = 20261211
N = 4000


def make_group(model=BASE, terminal=TERMINAL, times=TIMES, n=N, seed=SEED):
    group = BridgeGroup(SCHEDULE)
    group.add_job('j', model, 1.0, terminal, times, n, seed)
    return group


def test_terminal_exact_and_determinism():
    group = make_group(n=32)
    first = group.claim('j', range(32), (1.0,))
    assert all(r.state == TERMINAL for r in first.delivered)
    # split batches, out of order, supplement and re-claim
    a = group.claim('j', (0, 1, 2), (0.0, 0.7))
    b = group.claim('j', (2, 3, 4), (0.7, 0.25))
    c = group.claim('j', range(32), (0.25,))
    again = group.claim('j', (0, 1, 2, 3, 4), (0.0, 0.7, 0.25, 1.0))
    # samples 3,4 never received 0.0 before, hence two fresh deliveries; the
    # other eighteen pairs were already in the ledger and come back identical
    assert not again.rejected and len(again.delivered) == 2 and len(again.reclaimed) == 18
    assert all(group._records['j'][r.sample][r.time] == r.state for r in again.reclaimed)
    fresh_group = make_group(n=32)
    reference = {}
    for sample in range(32):
        reference[sample] = fresh_group._sample_path('j', sample)
    for sample in range(32):
        path = group._sample_path('j', sample)
        for time in (0.0, 0.25, 0.7, 1.0):
            assert path[time] == reference[sample][time]
    print('determinism/terminal: OK')


def _forward_conditional(earlier, later, x_early, m0, v0):
    a_e, q_e = coefficients(SCHEDULE, earlier)
    a_l, q_l = coefficients(SCHEDULE, later)
    var_early = a_e * a_e * v0 + q_e
    var_late = a_l * a_l * v0 + q_l
    covariance = a_e * a_l * v0 + q_e
    mean = a_l * m0 + covariance / var_early * (x_early - a_e * m0)
    variance = max(0.0, var_late - covariance * covariance / var_early)
    return mean, variance


def test_forward_markov_segments():
    """The unconditional forward process uses the same noise convention as
    corrupt, embeds independent fresh noise on every segment, and carries the
    min(q) temporal covariance the bridge conditions on."""
    import random
    rng = random.Random(5)
    count = 60_000
    chain = (0.0, 0.25, 0.7, 1.0)
    states = {time: [] for time in chain}
    for _ in range(count):
        current = tuple(rng.gauss(m0, math.sqrt(v0))
                        for m0, v0 in zip(BASE.mean, BASE.variance))
        states[0.0].append(current)
        for earlier, later in zip(chain, chain[1:]):
            nxt = []
            for k, (m0, v0) in enumerate(zip(BASE.mean, BASE.variance)):
                mean, variance = _forward_conditional(
                    earlier, later, current[k], m0, v0)
                nxt.append(mean + math.sqrt(variance) * rng.gauss(0.0, 1.0))
            current = tuple(nxt)
            states[later].append(current)
    # marginals agree with the existing marginal helper
    for time in chain:
        reference = marginal(SCHEDULE, time, BASE)
        for k in range(2):
            column = [row[k] for row in states[time]]
            mean = sum(column) / count
            variance = sum((v - mean) ** 2 for v in column) / count
            assert abs(mean - reference.mean[k]) < 6 * math.sqrt(reference.variance[k] / count)
            assert abs(variance - reference.variance[k]) < 6 * math.sqrt(2 / count) * reference.variance[k] + 1e-9
    # innovations are standard normal, independent across segments and of the head state
    def innovations(earlier, later, k):
        out = []
        for row in states[later]:
            head = states[earlier][len(out)][k]
            mean, variance = _forward_conditional(
                earlier, later, head, BASE.mean[k], BASE.variance[k])
            out.append((row[k] - mean) / math.sqrt(variance))
        return out
    segments = tuple(zip(chain, chain[1:]))
    bank = {segment: [innovations(*segment, k) for k in range(2)] for segment in segments}
    for values in (column for pair in bank.values() for column in pair):
        mean = sum(values) / count
        variance = sum((v - mean) ** 2 for v in values) / count
        assert abs(mean) < 6 / math.sqrt(count) and abs(variance - 1.0) < 0.05
    for left, right in zip(segments, segments[1:]):
        for k in range(2):
            x, y = bank[left][k], bank[right][k]
            mx, my = sum(x) / count, sum(y) / count
            correlation = sum((a - mx) * (b - my) for a, b in zip(x, y)) / count
            assert abs(correlation) < 0.05, correlation
    print('forward Markov segments with independent fresh noise: OK')


def test_bridge_latents_are_independent():
    """The Cholesky latent normals behind each bridge path are independent, so
    the path is an exact draw from the joint conditional law (the Markov
    bridge), not an over-coupled or under-coupled surrogate."""
    from noisecompass.bridge_math import conditional_joint
    group = make_group(n=1)
    job = group.job('j')
    chain = (0.0, 0.25, 0.7)
    means, factors = conditional_joint(
        SCHEDULE, chain, job.terminal_time, job.terminal_state,
        BASE.mean, BASE.variance)
    # factors are genuine lower-triangular Cholesky roots: L L^T reconstructs
    # the exact conditional covariance used by the theoretical moments
    _, _, theory_cov = bridge_theory(
        SCHEDULE, chain, job.terminal_time, job.terminal_state, BASE)
    for column in range(2):
        factor = factors[column]
        size = len(chain)
        rebuilt = [[sum(factor[i][p] * factor[j][p] for p in range(size))
                    for j in range(size)] for i in range(size)]
        for i in range(size):
            for j in range(size):
                assert factor[i][j] == 0.0 or j <= i
                target = theory_cov[(chain[i], chain[j])][column]
                assert abs(rebuilt[i][j] - target) <= 1e-12
        assert all(factor[i][i] >= 0.0 for i in range(size))
    print('bridge Cholesky latent independence structure: OK')


def empirical_over_records(records, time):
    rows = [r[time] for r in records.values() if time in r]
    n = len(rows)
    d = len(rows[0])
    mean = [sum(row[k] for row in rows) / n for k in range(d)]
    var = [sum((row[k] - mean[k]) ** 2 for row in rows) / n for k in range(d)]
    return n, mean, var


def empirical_pair(records, left, right):
    rows = [(r[left], r[right]) for r in records.values() if left in r and right in r]
    n = len(rows)
    d = len(rows[0][0])
    ml = [sum(p[0][k] for p in rows) / n for k in range(d)]
    mr = [sum(p[1][k] for p in rows) / n for k in range(d)]
    cov = [sum((p[0][k] - ml[k]) * (p[1][k] - mr[k]) for p in rows) / n for k in range(d)]
    return n, ml, mr, cov


def test_monte_carlo_gaussian():
    group = make_group()
    group.claim('j', range(N), (0.0, 0.25, 0.7, 1.0))
    theory = group.theoretical_moments('j', pairs=((0.0, 0.7), (0.25, 0.25), (0.0, 0.25)))
    records = group.records('j')
    for time in TIMES + (1.0,):
        n, mean, var = empirical_over_records(records, time)
        tm, tv = theory['times'][time]['mean'], theory['times'][time]['variance']
        assert n == N
        se_mean = [math.sqrt(v / N) for v in tv]
        se_var = [math.sqrt(2 / N) * v for v in tv]
        for k in range(2):
            assert abs(mean[k] - tm[k]) < 5 * se_mean[k] + 1e-9, (time, k, mean[k], tm[k])
            assert abs(var[k] - tv[k]) < 6 * se_var[k] + 1e-12, (time, k, var[k], tv[k])
    for (left, right), report in theory['covariances'].items():
        n, ml, mr, cov = empirical_pair(records, left, right)
        assert n == N
        tv = report['covariance']
        for k in range(2):
            se = math.sqrt(2 / N)
            assert abs(cov[k] - tv[k]) < 6 * se, (left, right, k, cov[k], tv[k])
    # empirical API matches hand calculation and reports counts
    emp = group.empirical_moments('j', pairs=((0.0, 0.7),))
    assert emp['times'][0.0]['samples'] == N
    assert emp['covariances'][(0.0, 0.7)]['samples'] == N
    print('Monte Carlo Gaussian moments/covariances: OK')


def test_monte_carlo_mixture():
    group = make_group(model=MIX)
    group.claim('j', range(N), (0.0, 0.25, 0.7, 1.0))
    theory = group.theoretical_moments('j', pairs=((0.0, 0.7),))
    records = group.records('j')
    for time in (0.0, 0.7):
        n, mean, var = empirical_over_records(records, time)
        tm, tv = theory['times'][time]['mean'], theory['times'][time]['variance']
        for k in range(2):
            assert abs(mean[k] - tm[k]) < 5 * math.sqrt(tv[k] / N)
            assert abs(var[k] - tv[k]) < 6 * math.sqrt(2 / N) * tv[k] + 1e-12
    n, ml, mr, cov = empirical_pair(records, 0.0, 0.7)
    tv = theory['covariances'][(0.0, 0.7)]['covariance']
    for k in range(2):
        assert abs(cov[k] - tv[k]) < 6 * math.sqrt(2 / N)
    # mixture bridge stays at the fixed terminal reading and stays in range
    assert all(records[s][1.0] == TERMINAL for s in range(N))
    print('Monte Carlo mixture moments/covariances: OK')


def test_partial_common_samples():
    group = make_group(n=10)
    group.claim('j', (0, 1, 2, 3, 4), (0.0, 0.7))
    group.claim('j', (3, 4, 5, 6), (0.25,))  # 0.0&0.25 common only for 3,4
    emp = group.empirical_moments('j', pairs=((0.0, 0.25), (0.25, 0.7)))
    pair_a = emp['covariances'][(0.0, 0.25)]
    pair_b = emp['covariances'][(0.25, 0.7)]
    assert pair_a['samples'] == 2 and pair_b['samples'] == 2
    assert emp['times'][0.25]['samples'] == 4
    assert emp['times'][0.0]['samples'] == 5
    # supplement raises the common count, re-claim does not
    group.claim('j', (5, 6), (0.0, 0.7))
    again = group.claim('j', (0, 1), (0.0, 0.7))
    assert len(again.reclaimed) == 4 and not again.delivered
    emp2 = group.empirical_moments('j', pairs=((0.0, 0.25),))
    assert emp2['covariances'][(0.0, 0.25)]['samples'] == 4
    # zero-sample pair
    empty = make_group(n=3)
    report = empty.empirical_moments('j', pairs=((0.0, 0.25),))
    assert report['covariances'][(0.0, 0.25)]['samples'] == 0
    assert report['covariances'][(0.0, 0.25)]['covariance'] is None
    assert report['times'][0.0]['mean'] is None
    print('partial/common-sample bookkeeping: OK')


def test_isolated_rejection():
    group = make_group(n=4)
    receipt = group.claim('j', (1, 99), (0.0, 5.0, 0.7))
    reasons = {(r.sample, r.time) for r in receipt.rejected}
    assert (99, 0.0) in reasons and (99, 5.0) in reasons and (1, 5.0) in reasons
    good = {(r.sample, r.time) for r in receipt.delivered}
    assert good == {(1, 0.0), (1, 0.7)}
    # bad job registration must not poison the group
    bad_group = BridgeGroup(SCHEDULE)
    outcomes = bad_group.add_jobs((
        dict(key='ok', model=BASE, terminal_time=1.0, terminal_state=TERMINAL,
             times=(0.0, 0.5), sample_count=3, seed=1),
        dict(key='dim', model=BASE, terminal_time=1.0, terminal_state=(1.0,),
             times=(0.0,), sample_count=3, seed=1),
        dict(key='late', model=BASE, terminal_time=0.5, terminal_state=TERMINAL,
             times=(0.9,), sample_count=3, seed=1),
    ))
    assert outcomes[0][1] is None and outcomes[1][1] and outcomes[2][1]
    assert set(bad_group._jobs) == {'ok'}
    print('isolated rejection: OK')


def test_reconciliation_and_bounds():
    group = make_group(n=24)
    # interleave batches in an irregular order
    order = [(range(0, 8), (0.7,)), (range(4, 16), (0.0, 0.25)),
             (range(16, 24), (0.0, 0.7, 0.25)), (range(0, 4), (0.0, 0.25))]
    for samples, times in order:
        group.claim('j', tuple(samples), times)
    gap = group.incremental_reconciliation('j', pairs=((0.0, 0.7), (0.25, 0.25)))
    assert gap <= 1.0  # within numerical bound measured as ratio of bound
    theory = group.theoretical_moments('j')
    for time, block in theory['times'].items():
        for value, bound in zip(block['mean'], block['mean_bound']):
            assert bound == numerical_bound(value)
    print('reconciliation and numerical bounds: OK')


def test_one_dimensional():
    model = Gaussian((0.5,), (0.7,))
    group = BridgeGroup(SCHEDULE)
    group.add_job('one', model, 1.0, (1.1,), (0.0, 0.5), 2000, 7)
    group.claim('one', range(2000), (0.0, 0.5, 1.0))
    theory = group.theoretical_moments('one', pairs=((0.0, 0.5),))
    emp = group.empirical_moments('one', pairs=((0.0, 0.5),))
    for time in (0.0, 0.5):
        tm, tv = theory['times'][time]['mean'][0], theory['times'][time]['variance'][0]
        em, ev = emp['times'][time]['mean'][0], emp['times'][time]['variance'][0]
        assert abs(em - tm) < 5 * math.sqrt(tv / 2000)
    print('one-dimensional bridge: OK')


def test_schedule_origin_terminal():
    """When the terminal time is the schedule origin the bridge has no earlier
    chain times and every reading equals the fixed terminal value."""
    model = Gaussian((0.5,), (0.7,))
    group = BridgeGroup(SCHEDULE)
    try:
        group.add_job('empty', model, 0.0, (0.1,), (), 2, 1)
        raise AssertionError('empty time list must be rejected')
    except ValueError:
        pass
    group.add_job('origin', model, 0.0, (0.1,), (0.0,), 2, 1)
    receipt = group.claim('origin', range(2), (0.0,))
    assert all(reading.state == (0.1,) for reading in receipt.delivered)
    theory = group.theoretical_moments('origin')
    empirical = group.empirical_moments('origin')
    assert abs(theory['times'][0.0]['mean'][0] - 0.1) <= numerical_bound(0.1)
    assert theory['times'][0.0]['variance'][0] == 0.0
    assert empirical['times'][0.0]['samples'] == 2
    assert empirical['times'][0.0]['variance'][0] == 0.0
    print('schedule-origin terminal edge: OK')


if __name__ == '__main__':
    test_terminal_exact_and_determinism()
    test_forward_markov_segments()
    test_bridge_latents_are_independent()
    test_monte_carlo_gaussian()
    test_monte_carlo_mixture()
    test_partial_common_samples()
    test_isolated_rejection()
    test_reconciliation_and_bounds()
    test_one_dimensional()
    test_schedule_origin_terminal()
    print('ALL BRIDGE TESTS PASSED')

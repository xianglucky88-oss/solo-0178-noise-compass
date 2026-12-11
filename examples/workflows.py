"""Deterministic demonstrations through the public APIs."""
from contextlib import contextmanager
from noisecompass import *


SCHEDULE = Schedule((0., .25, .7, 1.), (.2, 1., .8, 4.))
BASE = Gaussian((1.3, -.6), (.3, 1.8))
X = (.8, -1.2)


@contextmanager
def rejected():
    """Verify that a demo's invalid input raises ValueError."""
    try:
        yield
    except ValueError:
        return
    raise AssertionError('expected ValueError')


def demo_corruption():
    from math import sqrt
    scale, v = coefficients(SCHEDULE, .7)
    value = corrupt(SCHEDULE, .7, X, (-1., 2.))
    assert corrupt(SCHEDULE, 0, X, (1, 2)) == X
    assert abs(value[1] - scale * X[1] - 2 * sqrt(v)) < 1e-12
    with rejected():
        corrupt(SCHEDULE, 1.1, X, (1, 2))
    return value


def demo_forward():
    result = transport(SCHEDULE, gaussian_score(BASE, SCHEDULE), X, 0, 1)
    expected = analytic_transport(SCHEDULE, BASE, X, 0, 1)
    assert result.status == 'complete' and max(abs(a - b) for a, b in zip(result.state, expected)) < 3e-6
    with rejected():
        transport(SCHEDULE, gaussian_score(BASE, SCHEDULE), (1,), 0, 1)
    return {'path': result.state, 'expected': expected, 'evaluations': result.evaluations}


def demo_inverse():
    forward, reverse, error = roundtrip(SCHEDULE, gaussian_score(BASE, SCHEDULE), X, 0, 1)
    assert forward.status == reverse.status == 'complete' and error < 5e-6
    assert {s.target for s in reverse.steps if s.accepted} >= {.7, .25, 0}
    with rejected():
        Schedule((0, .7, .4), (1, 1, 1))
    return {'closed_error': error, 'reverse_steps': len(reverse.steps)}


def demo_density():
    terminal = marginal(SCHEDULE, 1, BASE)
    calc = lambda options: likelihood(SCHEDULE, gaussian_differential(BASE, SCHEDULE), terminal.logpdf, X, 0, 1, options)
    result = calc(SolverOptions())
    assert abs(result.value - BASE.logpdf(X)) < 3e-6 and calc(SolverOptions(evaluations=1)).value is None
    return {'estimated': result.value, 'closed': BASE.logpdf(X)}


def demo_finite():
    score = gaussian_score(BASE, SCHEDULE)
    diff = finite_difference(score)
    target = gaussian_differential(BASE, SCHEDULE)(.25, X)
    assert abs(diff(.25, X)[1] - target[1]) < 1e-7
    value = likelihood(SCHEDULE, diff, marginal(SCHEDULE, 1, BASE).logpdf, X, 0, 1)
    assert abs(value.value - BASE.logpdf(X)) < 3e-6
    with rejected():
        finite_difference(score, 1e-18)
    return {'finite': diff(.25, X)[1], 'closed': target[1]}


def demo_mixture():
    model = Mixture((BASE, Gaussian((-2.0, .7), (.15, 1))), (2, 3))
    result = likelihood(SCHEDULE, mixture_differential(model, SCHEDULE),
                        lambda v: model.logpdf(SCHEDULE, 1, v), X, 0, 1)
    expected = model.logpdf(SCHEDULE, 0, X)
    assert abs(result.value - expected) < 1.5e-5
    with rejected():
        Mixture((BASE,), (0,))
    return {'density_error': result.value - expected}


def demo_tolerance():
    configs = (SolverOptions(atol=1e-3, rtol=1e-3), SolverOptions(atol=1e-9, rtol=1e-9))
    values = convergence(SCHEDULE, gaussian_score(BASE, SCHEDULE), X, 0, 1,
                         configs, analytic_transport(SCHEDULE, BASE, X, 0, 1))
    assert values[1]['error'] < values[0]['error'] and values[1]['evaluations'] > values[0]['evaluations']
    with rejected():
        SolverOptions(initial_step=.3, max_step=.2)
    return values


def demo_budget():
    options = SolverOptions(atol=1e-13, rtol=1e-13, initial_step=.2, evaluations=4)
    result = transport(SCHEDULE, gaussian_score(BASE, SCHEDULE), X, 0, 1, options)
    assert result.status == 'budget_exhausted' and result.evaluations == 4
    assert len(result.steps) == 1 and not result.steps[0].accepted and result.time == 0 and result.state == X
    from noisecompass import audit_trace
    assert audit_trace(result, 0, 1) == (0, 1)
    from dataclasses import replace
    with rejected():
        audit_trace(replace(result, evaluations=3), 0, 1)


def demo_ensemble():
    end = marginal(SCHEDULE, 1, BASE)
    actual = ensemble(SCHEDULE, gaussian_score(BASE, SCHEDULE), end, 12, 20, 0, 1)
    from noisecompass.rng import draw_noise
    from math import sqrt
    expected = [analytic_transport(SCHEDULE, BASE,
                tuple(m + sqrt(v) * a for m, v, a in zip(end.mean, end.variance, z)), 1, 0)
                for z in draw_noise(2, 12, 20)]
    assert all(max(abs(a - b) for a, b in zip(p.state, e)) < 7e-6 for p, e in zip(actual, expected))
    missing, = ensemble(SCHEDULE, gaussian_score(BASE, SCHEDULE), end, 1, 20, 0, 1, SolverOptions(evaluations=0))
    report = ensemble_moments((*actual, missing))
    assert report['complete'] == 12 and report['failed'] == 1
    return report


def demo_equilibrium():
    prior = Gaussian((0., 0.), (1., 1.))
    flow = transport(SCHEDULE, gaussian_score(prior, SCHEDULE), X, 1, 0)
    report = likelihood(SCHEDULE, gaussian_differential(prior, SCHEDULE), prior.logpdf, X, 0, 1)
    assert flow.state == X and report.value == prior.logpdf(X)
    with rejected():
        transport(SCHEDULE, lambda _t, _x: (float('nan'), 0), X, 0, 1)
    return {'state': flow.state, 'logpdf': report.value}


def demo_shared_flow():
    from noisecompass import FlowBatch, Gaussian, Schedule, SolverOptions, gaussian_score, transport

    schedule = Schedule((0, .4, 1), (1, 2, 1))
    score = gaussian_score(Gaussian((1.2,), (.5,)), schedule)
    options = SolverOptions(atol=1e-10, rtol=1e-9)
    batch = FlowBatch(schedule)
    batch.add_transport('forward', score, (0,), 0, 1, options)
    batch.add_transport('reverse', score, (1,), 1, 0, options)
    batch.add_transport('limited', score, (1,), 1, 0, SolverOptions(evaluations=3))
    first = batch.advance(5)
    assert first.evaluations == 4 and first.paused == ('reverse', 'forward') and first.exhausted == ('limited',)
    assert batch.result('forward').status == 'paused' and batch.result('reverse').evaluations == 0
    finished = batch.advance(10_000)
    assert not finished.paused and finished.complete == ('forward', 'reverse')
    assert batch.result('forward') == transport(schedule, score, (0,), 0, 1, options)
    assert batch.result('reverse') == transport(schedule, score, (1,), 1, 0, options)


def demo_reading_batch():
    from math import fsum, sqrt
    from noisecompass import ReadingBatch

    schedule = Schedule((0., .5, 1.), (.4, .8, .6))

    def step(state, s, t, noise):
        from noisecompass import coefficients
        a_s, _ = coefficients(schedule, s)
        a_t, _ = coefficients(schedule, t)
        m = a_t / a_s
        return tuple(m * x + sqrt(1 - m * m) * z for x, z in zip(state, noise))

    clean_a, clean_b = (.4, -.7), (-.3, .9)
    a2 = step(clean_a, 0, .2, (.3, -.5))
    a7 = step(a2, .2, .7, (.2, .4))
    b3 = step(clean_b, 0, .3, (.1, -.2))
    b6 = step(b3, .3, .6, (.3, .1))
    b9 = step(b6, .6, .9, (-.2, .25))

    def build(sched=schedule):
        batch = ReadingBatch(sched)
        batch.declare('alpha', clean_a, (.2, .7), (('g1', .1, .4, 'station-c', (.05, -.1)),))
        batch.declare('beta', clean_b, (.3, .6, .9),
                      (('g2', .25, .8, 'station-c', (.2, .15)),
                       ('g3', .5, .95, 'station-d', (-.1, .05))))
        batch.declare('gamma', (1.1, .2), (.45, .85))
        batch.declare('delta', (.6, -.4), (.55,))
        batch.submit('station-b', 'beta', .6, b6)
        batch.submit('station-a', 'alpha', .2, a2)
        batch.submit('station-a', 'alpha', .2, a2)  # identical return counts once
        batch.submit('station-a', 'alpha', 0, clean_a)  # zero-time reading agrees
        batch.submit('station-c', 'beta', .9, b9)
        batch.submit('station-b', 'beta', .3, b3)
        batch.submit('station-a', 'alpha', .7, a7)
        batch.submit('station-a', 'gamma', .45, (1.0, .3))  # .85 never arrives
        batch.submit('station-a', 'delta', .55, (.5, -.3))
        batch.submit('station-b', 'delta', .55, (.51, -.3))  # conflicting evidence
        return batch

    batch = build()
    assert batch.pending == ('gamma',) and batch.conflicted == ('delta',)
    with rejected():
        batch.train(2.0, 1e-3)
    report = batch.seal()
    assert report.valid == ('alpha', 'beta') and report.excluded == ('gamma', 'delta')
    assert batch.exclusion_reasons == {'gamma': 'missing', 'delta': 'conflict'}
    with rejected():
        batch.submit('station-a', 'alpha', .2, a2)
    with rejected():
        batch.conditional('gamma', .5)

    # missing-time query matches the bridge moments of the bracketing evidence
    from noisecompass import coefficients
    m1 = coefficients(schedule, .4)[0] / coefficients(schedule, .2)[0]
    m2 = coefficients(schedule, .7)[0] / coefficients(schedule, .4)[0]
    mab = coefficients(schedule, .7)[0] / coefficients(schedule, .2)[0]
    v1, v2, vab = 1 - m1 * m1, 1 - m2 * m2, 1 - mab * mab
    w = m2 * v1 / vab
    est = batch.conditional('alpha', .4)
    assert all(abs(v - v1 * v2 / vab) < 1e-12 for v in est.variance)
    assert all(abs(m - ((m1 - w * mab) * x + w * y)) < 1e-12
               for m, x, y in zip(est.mean, a2, a7))

    result = batch.train(2.0, 1e-12)
    assert result.updated
    assert abs(result.total_loss - (result.prediction_loss + 2.0 * result.calibration_loss)) < 1e-12
    # prediction gradient follows the conditional mean of the residual difference
    est_e, est_l = batch.conditional('alpha', .1), batch.conditional('alpha', .4)
    ae, al = coefficients(schedule, .1)[0], coefficients(schedule, .4)[0]
    mu_d = tuple(y - x - (al - ae) * c for x, y, c in zip(est_e.mean, est_l.mean, clean_a))
    grad = result.prediction_gradients['station-c']['alpha', 'g1']
    assert all(abs(g - 2 * (p - m) / 3) < 1e-9 for g, p, m in zip(grad, (.05, -.1), mu_d))
    # knot-rate gradient matches finite differences of the total loss
    for j in range(3):
        delta = [0.0, 0.0, 0.0]
        delta[j] = 1e-6
        plus = build(Schedule(schedule.times, tuple(r + d for r, d in zip(schedule.rates, delta))))
        minus = build(Schedule(schedule.times, tuple(r - d for r, d in zip(schedule.rates, delta))))
        plus.seal()
        minus.seal()
        fd = (plus.train(2.0, 1e-12).total_loss - minus.train(2.0, 1e-12).total_loss) / 2e-6
        assert abs(result.rate_gradient[j] - fd) < 1e-6 * max(1, abs(fd))
    # a legal step commits and drives the single-time query; an illegal one is kept out
    stepped = batch.train(2.0, 1e-3)
    assert stepped.updated
    assert batch.schedule.rates == tuple(r - 1e-3 * g for r, g in zip(result.schedule.rates, stepped.rate_gradient))
    assert batch.corrupt(.7, clean_a, (1., -1.)) == corrupt(batch.schedule, .7, clean_a, (1., -1.))
    kept = batch.schedule
    refused = batch.train(2.0, 1e12)
    assert not refused.updated and batch.schedule is kept and refused.schedule is kept
    assert refused.prediction_loss == refused.prediction_loss and len(refused.rate_gradient) == 3
    return {'valid': report.valid, 'total_loss': result.total_loss}


DEMOS = {
    'shared_flow': demo_shared_flow,
    'reading_batch': demo_reading_batch,
    'corruption': demo_corruption,
    'forward': demo_forward,
    'inverse': demo_inverse,
    'density': demo_density,
    'finite': demo_finite,
    'mixture': demo_mixture,
    'tolerance': demo_tolerance,
    'budget': demo_budget,
    'ensemble': demo_ensemble,
    'equilibrium': demo_equilibrium,
}


def main():
    from argparse import ArgumentParser

    parser = ArgumentParser(description='Run one or all deterministic workflow examples.')
    parser.add_argument('workflow', choices=(*DEMOS, 'all'))
    selected = parser.parse_args().workflow
    names = DEMOS.keys() if selected == 'all' else (selected,)
    for name in names:
        DEMOS[name]()
        print(f'{name}: OK')


if __name__ == '__main__':
    main()

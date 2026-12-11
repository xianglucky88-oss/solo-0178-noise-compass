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
    assert first.evaluations == 5 and first.paused == ('reverse', 'forward') and first.exhausted == ('limited',)
    assert batch.result('forward').status == 'paused' and batch.result('reverse').evaluations == 0
    twice = batch.advance(3)
    assert twice.evaluations == 3 and twice.total_evaluations == 8
    finished = batch.advance(10_000)
    assert not finished.paused and finished.complete == ('forward', 'reverse')
    assert batch.result('forward') == transport(schedule, score, (0,), 0, 1, options)
    assert batch.result('reverse') == transport(schedule, score, (1,), 1, 0, options)


def demo_shared_model():
    from noisecompass import (FlowBatch, Gaussian, Schedule, SampleReply,
                              SolverOptions, gaussian_differential, gaussian_score,
                              likelihood, marginal, transport)

    schedule = Schedule((0, .4, 1), (1, 2, 1))
    base = Gaussian((1.2,), (.5,))
    score = gaussian_score(base, schedule)
    differential = gaussian_differential(base, schedule)
    terminal = marginal(schedule, 1, base).logpdf
    options = SolverOptions(atol=1e-10, rtol=1e-9)

    def answer(sample):
        callback = score if sample.kind == 'transport' else differential
        return callback(sample.time, sample.input)

    batch = FlowBatch(schedule)
    batch.add_transport('forward', score, (0,), 0, 1, options)
    batch.add_likelihood('density', differential, terminal, (0,), 0, 1, options)
    batch.add_transport('fragile', score, (1,), 1, 0, options)
    first = batch.request(200)
    assert {sample.key for sample in first.samples} == {'forward', 'density', 'fragile'}
    assert len({sample.identity for sample in first.samples}) == 3
    assert all(batch.audit(key).sent == 1 for key in ('forward', 'density', 'fragile'))
    progress = batch.deliver(first, [SampleReply(sample.identity, value=answer(sample))
                                     for sample in reversed(first.samples)])
    assert progress.evaluations == 3 and progress.paused
    assert [usage.sent for usage in progress.usage] == [1, 1, 1]
    assert [usage.recorded for usage in progress.usage] == [0, 0, 0]

    mixed = batch.request(3)
    assert {sample.key for sample in mixed.samples} == {'forward', 'density', 'fragile'}
    victim = next(sample for sample in mixed.samples if sample.key == 'fragile')
    failed = batch.deliver(mixed, [
        SampleReply(sample.identity,
                    error=RuntimeError('model rejected sample') if sample is victim
                    else None,
                    value=None if sample is victim else answer(sample))
        for sample in mixed.samples])
    assert failed.failed == ('fragile',)
    assert batch.audit('fragile').sent == 2 and batch.audit('fragile').recorded == 0
    assert set(failed.failed).isdisjoint({'forward', 'density'})
    fragile = batch.result('fragile')
    assert fragile.error_type == 'RuntimeError' and fragile.attempted_evaluations == 2
    assert fragile.last_valid.status == 'paused' and fragile.last_valid.steps == ()
    assert isinstance(batch.result('forward'), type(transport(
        schedule, score, (0,), 0, 1, SolverOptions(evaluations=0))))

    while (request := batch.request(512)).samples:
        batch.deliver(request, [SampleReply(sample.identity, value=answer(sample))
                                for sample in request.samples])
    for key in ('forward', 'density'):
        usage = batch.audit(key)
        assert usage.recorded == usage.sent and usage.pending == 0
    assert batch.audit('fragile').sent == 2 and batch.audit('fragile').pending == 2
    assert batch.result('fragile') == fragile
    assert fragile.last_valid.time == 1 and fragile.last_valid.state == (1,)
    assert batch.result('forward') == transport(schedule, score, (0,), 0, 1, options)
    assert batch.result('density') == likelihood(schedule, differential, terminal,
                                                 (0,), 0, 1, options)
    assert [usage.recorded for usage in batch.audits()] == [2480, 2540, 0]
    return {'failed': failed.failed, 'recorded': [usage.recorded
                                                  for usage in batch.audits()]}


DEMOS = {
    'shared_flow': demo_shared_flow,
    'shared_model': demo_shared_model,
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

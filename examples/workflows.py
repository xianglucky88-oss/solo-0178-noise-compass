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


def demo_bridge():
    from noisecompass import BridgeGroup, Gaussian, Mixture, numerical_bound

    schedule = Schedule((0., .25, .7, 1.), (.2, 1., .8, 4.))
    model = Mixture((BASE, Gaussian((-2.0, .7), (.15, 1.))), (2, 3))
    terminal = (0.8, -1.2)
    group = BridgeGroup(schedule)
    group.add_job('mix', model, 1.0, terminal, (0.0, 0.25, 0.7), 16, 17)
    # claim in batches, out of order; supplements and re-claims stay consistent
    first = group.claim('mix', range(8), (0.7,))
    second = group.claim('mix', range(4, 16), (0.0, 0.25))
    supplement = group.claim('mix', (8, 9), (0.7,))
    reclaimed = group.claim('mix', range(4), (0.0, 0.25, 0.7))
    assert len(first.delivered) == 8 and len(second.delivered) == 24
    assert len(supplement.delivered) == 2 and not supplement.reclaimed
    # samples 0-3 only held 0.7 from the first batch; their 0.0/0.25 readings
    # are fresh supplements, while their 0.7 reading comes back identical
    assert len(reclaimed.delivered) == 8 and len(reclaimed.reclaimed) == 4
    assert all(group.records('mix')[r.sample][r.time] == r.state
               for r in (*reclaimed.delivered, *reclaimed.reclaimed))
    # terminal reading is fixed to the declared value on every sample
    terminal_receipt = group.claim('mix', range(16), (1.0,))
    assert all(r.state == terminal for r in terminal_receipt.delivered)
    # invalid times and sample numbers are rejected for that job only
    bad = group.claim('mix', (0, 99), (5.0, 0.7))
    assert {(r.sample, r.time) for r in bad.rejected} == {(0, 5.0), (99, 5.0), (99, 0.7)}
    # theoretical and empirical reports share the common-sample denominator
    theory = group.theoretical_moments('mix', pairs=((0.0, 0.7),))
    empirical = group.empirical_moments('mix', pairs=((0.0, 0.7),))
    pair = empirical['covariances'][(0.0, 0.7)]
    common = sum(1 for values in group.records('mix').values()
                 if 0.0 in values and 0.7 in values)
    assert pair['samples'] == common and len(pair['covariance']) == 2
    # a pure re-claim changes no reading and cannot raise the sample count
    group.claim('mix', range(common), (0.0, 0.7))
    assert group.empirical_moments('mix', pairs=((0.0, 0.7),)
                                   )['covariances'][(0.0, 0.7)]['samples'] == common
    for value, bound in zip(theory['covariances'][(0.0, 0.7)]['covariance'],
                            theory['covariances'][(0.0, 0.7)]['bound']):
        assert bound == numerical_bound(value)
    # an out-of-range job or dimension mismatch never enters the group
    rejected_jobs = BridgeGroup(schedule).add_jobs((
        dict(key='good', model=Gaussian((0.,), (1.,)), terminal_time=1.0,
             terminal_state=(0.2,), times=(0.0,), sample_count=2, seed=1),
        dict(key='wrong_dim', model=Gaussian((0., 0.), (1., 1.)), terminal_time=1.0,
             terminal_state=(0.2,), times=(0.0,), sample_count=2, seed=1),
        dict(key='late_time', model=Gaussian((0.,), (1.,)), terminal_time=0.5,
             terminal_state=(0.2,), times=(0.9,), sample_count=2, seed=1),
    ))
    assert rejected_jobs[0][1] is None and rejected_jobs[1][1] and rejected_jobs[2][1]
    return {'common_samples': common,
            'theoretical_covariance': theory['covariances'][(0.0, 0.7)]['covariance']}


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


DEMOS = {
    'shared_flow': demo_shared_flow,
    'bridge': demo_bridge,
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

"""Conditional Gaussian-bridge moments for the variance-preserving diffusion.

The forward reference process is the Markov diffusion behind
:mod:`noisecompass.corrupt`. Writing ``x_t = a(t) x0 + e_t`` where the marginal
noise has variance ``q(t) = 1 - a(t)^2``, independent segment increments make
the embedded-noise covariance ``Cov(e_s, e_t) = min(q(s), q(t))``. Hence for a
diagonal-Gaussian component with prior mean ``m0`` and variance ``v0``

    Cov(x_s, x_t) = a(s) a(t) v0 + min(q(s), q(t)).

Conditioning the full joint Gaussian on a fixed terminal reading gives exact
conditional means, variances and cross-time covariances; a Gaussian mixture
averages the component laws and adds the between-component dispersion.
"""
from math import fsum, log, sqrt

from .coefficients import coefficients
from .gaussian import Gaussian
from .logweights import normalize


def model_parts(model):
    """Return (dimension, component means, component variances, weights)."""
    if isinstance(model, Gaussian):
        return len(model.mean), (model.mean,), (model.variance,), (1.0,)
    weights = tuple(model.weights)
    means = tuple(component.mean for component in model.components)
    variances = tuple(component.variance for component in model.components)
    return len(means[0]), means, variances, weights


def component_marginal(schedule, t, mean, variance):
    scale, added = coefficients(schedule, t)
    return (tuple(scale * m for m in mean),
            tuple(scale * scale * v + added for v in variance))


def _joint_covariance(schedule, left, right, prior_variance, dimension):
    a_left, q_left = coefficients(schedule, left)
    a_right, q_right = coefficients(schedule, right)
    shared_noise = min(q_left, q_right)
    return tuple(a_left * a_right * v0 + shared_noise for v0 in prior_variance)


def bridge_conditional(schedule, earlier, later, later_state, model=None):
    """Conditional law of x_earlier given x_later for one diagonal component.

    With ``model is None`` the stationary standard-normal reference law of the
    variance-preserving diffusion is used, giving the schedule-only Markov
    reverse transition. With a component it is the exact Gaussian regression
    including the component prior mean. Returns ``(mean, variance)``.
    """
    a_early, q_early = coefficients(schedule, earlier)
    a_late, q_late = coefficients(schedule, later)
    dimension = len(later_state)
    if model is None:
        prior_means = tuple(0.0 for _ in range(dimension))
        prior_vars = tuple(1.0 for _ in range(dimension))
    else:
        prior_means, prior_vars = model.mean, model.variance
    mean_early = tuple(a_early * m for m in prior_means)
    var_early = tuple(a_early * a_early * v0 + q_early for v0 in prior_vars)
    mean_late = tuple(a_late * m for m in prior_means)
    var_late = tuple(a_late * a_late * v0 + q_late for v0 in prior_vars)
    covariance = _joint_covariance(schedule, earlier, later, prior_vars, dimension)
    mean = tuple(
        m_early + c / v_late * (x_late - m_late)
        for m_early, c, v_late, x_late, m_late
        in zip(mean_early, covariance, var_late, later_state, mean_late))
    variance = tuple(
        max(0.0, v_early_dim - c * c / v_late_dim)
        for v_early_dim, c, v_late_dim in zip(var_early, covariance, var_late))
    return mean, variance


def terminal_posterior(schedule, terminal_time, terminal_state, model):
    """Mixture responsibilities and component marginals at the terminal time."""
    _, means, variances, weights = model_parts(model)
    marginals = tuple(component_marginal(schedule, terminal_time, m, v)
                      for m, v in zip(means, variances))
    log_terms = []
    for weight, (marg_mean, marg_var) in zip(weights, marginals):
        quad = fsum((x - m) ** 2 / max(var, 1e-300)
                    for x, m, var in zip(terminal_state, marg_mean, marg_var))
        log_det = fsum(log(max(var, 1e-300)) for var in marg_var)
        log_terms.append(log(weight) - 0.5 * (log_det + quad))
    _, responsibilities = normalize(tuple(log_terms))
    return marginals, responsibilities


def bridge_theory(schedule, times, terminal_time, terminal_state, model):
    """Exact conditional moments given the fixed terminal reading.

    Returns dictionaries: ``means`` and ``variances`` keyed by time, and
    ``covariances`` keyed by an ordered time pair. Each value is a per-dimension
    tuple. Mixture laws include within- and between-component contributions.
    """
    _, comp_means, comp_vars, _ = model_parts(model)
    marginals, responsibilities = terminal_posterior(
        schedule, terminal_time, terminal_state, model)
    dimension = len(terminal_state)
    ordered = tuple(dict.fromkeys(times))
    a_terminal, q_terminal = coefficients(schedule, terminal_time)

    component_means_at, component_vars_at = {}, {}
    for time in ordered:
        means, variances = [], []
        for prior_mean, prior_var in zip(comp_means, comp_vars):
            law = Gaussian(prior_mean, prior_var)
            mean, variance = bridge_conditional(
                schedule, time, terminal_time, terminal_state, law)
            means.append(mean)
            variances.append(variance)
        component_means_at[time] = tuple(means)
        component_vars_at[time] = tuple(variances)

    means, variances = {}, {}
    for time in ordered:
        means[time] = tuple(
            fsum(responsibilities[c] * component_means_at[time][c][k]
                 for c in range(len(responsibilities)))
            for k in range(dimension))
        within = tuple(
            fsum(responsibilities[c] * component_vars_at[time][c][k]
                 for c in range(len(responsibilities)))
            for k in range(dimension))
        between = tuple(
            fsum(responsibilities[c] * component_means_at[time][c][k] ** 2
                 for c in range(len(responsibilities))) - means[time][k] ** 2
            for k in range(dimension))
        variances[time] = tuple(w + b for w, b in zip(within, between))

    covariances = {}
    for left in ordered:
        for right in ordered:
            component_cross = []
            for c, prior_var in enumerate(comp_vars):
                joint = _joint_covariance(
                    schedule, left, right, prior_var, dimension)
                left_late = _joint_covariance(
                    schedule, left, terminal_time, prior_var, dimension)
                right_late = _joint_covariance(
                    schedule, right, terminal_time, prior_var, dimension)
                terminal_var = tuple(
                    a_terminal * a_terminal * v0 + q_terminal for v0 in prior_var)
                component_cross.append(tuple(
                    joint[k] - left_late[k] * right_late[k] / terminal_var[k]
                    for k in range(dimension)))
            within = tuple(
                fsum(responsibilities[c] * component_cross[c][k]
                     for c in range(len(responsibilities)))
                for k in range(dimension))
            between = tuple(
                fsum(responsibilities[c]
                     * component_means_at[left][c][k]
                     * component_means_at[right][c][k]
                     for c in range(len(responsibilities)))
                - means[left][k] * means[right][k]
                for k in range(dimension))
            covariances[(left, right)] = tuple(w + b for w, b in zip(within, between))
    return means, variances, covariances


def conditional_joint(schedule, chain, terminal_time, terminal_state, prior_mean, prior_var):
    """Conditional mean and Cholesky factor of the chain given the terminal state.

    Dimensions are independent under a diagonal component, so one ``d x d``
    factor would not capture the chain; instead a per-dimension lower-triangular
    factor over the chain times is returned. Sampling with independent standard
    normals reproduces the exact Markov bridge, including independent fresh
    noise on every forward segment.
    """
    chain = tuple(chain)
    dimension = len(terminal_state)
    if not chain:
        return [[] for _ in range(dimension)], [[] for _ in range(dimension)]
    scales, noises = zip(*(coefficients(schedule, t) for t in chain))
    full_times = (*chain, terminal_time)
    full_scales = (*scales, coefficients(schedule, terminal_time)[0])
    full_noises = (*noises, coefficients(schedule, terminal_time)[1])

    def covariance(i, j, v0):
        return full_scales[i] * full_scales[j] * v0 + min(full_noises[i], full_noises[j])

    means, factors = [], []
    for k in range(dimension):
        m0, v0 = prior_mean[k], prior_var[k]
        count = len(chain)
        terminal_index = count
        terminal_var = covariance(terminal_index, terminal_index, v0)
        cond_mean = [
            full_scales[i] * m0
            + covariance(i, terminal_index, v0) / terminal_var
            * (terminal_state[k] - full_scales[terminal_index] * m0)
            for i in range(count)]
        cond_cov = [
            [covariance(i, j, v0)
             - covariance(i, terminal_index, v0)
             * covariance(j, terminal_index, v0) / terminal_var
             for j in range(count)]
            for i in range(count)]
        factor = [[0.0] * count for _ in range(count)]
        for i in range(count):
            for j in range(i + 1):
                accumulated = fsum(factor[i][p] * factor[j][p] for p in range(j))
                if i == j:
                    factor[i][j] = sqrt(max(0.0, cond_cov[i][i] - accumulated))
                else:
                    factor[i][j] = ((cond_cov[i][j] - accumulated) / factor[j][j]
                                    if factor[j][j] > 0.0 else 0.0)
        means.append(cond_mean)
        factors.append(factor)
    return means, factors

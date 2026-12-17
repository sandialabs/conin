"""Read-only CPU checks for Figure 4 and Table 4 in TMLR draft 22.

Run with python audit_energy.py. The two 100-trial comparisons use fresh draws
from one advancing generator. The notebook does not store the original trials.
All reported hours are zero-based, as in the figure.
"""
import inspect
from pathlib import Path
import sys

import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.stats import norm
from scipy.special import log_ndtr
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import continuous_states as model


# Mirror continuous_statespace.ipynb, including its floating-point rounding.
T, K, A, LIMIT = 72, 200, 0.9, 3
VAR = 1 / (1 - A**2)
HOURS = np.arange(T)
CENTER = -4 * np.cos(2 * np.pi * HOURS / 24) + 6
LOW = np.floor(CENTER - 2).astype(int).clip(0)
HIGH = np.ceil(CENTER + 2).astype(int)


def simulate(**kwargs):
    return model.simulate_1d_ssm_budget_constrained_truncated(
        T, A, 1, 1, 1, LOW, HIGH, LIMIT, x0=0., **kwargs)


def excess(budget, low=LOW, high=HIGH):
    return np.maximum(low - budget, 0) + np.maximum(budget - high, 0)


class Grid:
    """Use the notebook's grid and kernels, independently track absolute budgets."""

    def __init__(self, low=LOW, high=HIGH, *, bins_per_unit=None):
        self.low, self.high = low, high
        if bins_per_unit is not None:
            self._aligned_grid(bins_per_unit)
            return
        radius = 3 * np.sqrt(VAR)
        self.edges, self.x = model.build_1d_grid(-radius, radius, K)
        self.pi = model.build_1d_initial_prob(self.edges, 0, VAR)
        self.P = model.build_1d_transition_matrix(self.x, self.edges, A, 1)
        self.r = model.build_resource_values(self.x, LIMIT)
        np.testing.assert_array_equal(self.r, np.trunc(self.x).clip(-LIMIT, LIMIT))
        with np.errstate(divide='ignore'):
            self.log_P = np.log(self.P)

    def _aligned_grid(self, bins_per_unit):
        """Equal-width interior cells, two unbounded tail cells, no row truncation."""
        m = bins_per_unit
        self.edges = np.arange(-25*m, 25*m+1) / m
        self.x = (self.edges[1:] + self.edges[:-1]) / 2
        self.edges[[0, -1]] = [-np.inf, np.inf]
        self.r = model.build_resource_values(self.x, LIMIT)

        def log_masses(mu, sd):
            left, right = (self.edges[:-1] - mu) / sd, (self.edges[1:] - mu) / sd
            # Reflect the right tail to avoid cancellation in the CDF.
            lo = log_ndtr(np.where(left > 0, -right, left))
            hi = log_ndtr(np.where(left > 0, -left, right))
            return hi + np.log(-np.expm1(lo - hi))

        self.pi = np.exp(log_masses(0., np.sqrt(VAR)))
        self.log_P = log_masses(A * self.x[:, None], 1.)
        self.P = np.exp(self.log_P)
        np.testing.assert_allclose(self.pi.sum(), 1., rtol=1e-13)
        np.testing.assert_allclose(self.P.sum(axis=1), 1., rtol=1e-13)
        self._check_thresholds()

    def _check_thresholds(self):
        jumps = np.array([-3., -2., -1., 1., 2., 3.])
        probe = np.r_[-1e6, np.nextafter(jumps, -np.inf), jumps,
                      np.nextafter(jumps, np.inf), 1e6]
        np.testing.assert_array_equal(self.project_resources(probe),
                                      np.trunc(probe).clip(-LIMIT, LIMIT))

    def project_resources(self, x):
        assert self.edges[0] < x.min() <= x.max() < self.edges[-1]
        # A threshold value belongs to the cell farther from zero.
        pos = np.searchsorted(self.edges, x, side='right')
        neg = np.searchsorted(self.edges, x, side='left')
        return self.r[np.where(x >= 0, pos, neg) - 1]

    def decode(self, emissions, constrained):
        """Maximize the joint log score. Each row is one feasible budget value."""
        change = self.r if constrained else np.zeros(len(self.x), dtype=int)
        low, high = (self.low, self.high) if constrained else (np.zeros(T, int), np.zeros(T, int))
        start = np.arange(low[0], high[0] + 1)[:, None]
        values = [np.where(start == change, np.log(self.pi) + emissions[0], -np.inf)]
        for t in range(1, T):
            # For a fixed state k and budget b, the previous budget must be b-r(k).
            previous = np.arange(low[t], high[t] + 1)[:, None] - change - low[t-1]
            best = (values[-1][:, :, None] + self.log_P).max(axis=1)
            valid = (previous >= 0) & (previous < len(best))
            incoming = best[np.where(valid, previous, 0), np.arange(len(self.x))]
            values.append(np.where(valid, incoming + emissions[t], -np.inf))

        row, k = np.unravel_index(values[-1].argmax(), values[-1].shape)
        path = np.empty(T, dtype=int)
        path[-1] = k
        budget = low[-1] + row
        for t in range(T - 1, 0, -1):
            budget -= change[path[t]]
            path[t-1] = (values[t-1][budget - low[t-1]] + self.log_P[:, path[t]]).argmax()
        score = values[-1].max()
        direct = (np.log(self.pi[path[0]]) + self.log_P[path[:-1], path[1:]].sum()
                  + emissions[HOURS, path].sum())
        np.testing.assert_allclose(score, direct, atol=1e-10, rtol=0)
        if constrained:
            assert not excess(self.r[path].cumsum(), low, high).any()
        return path, score

    def trial(self, y, spacing, check_torch=False, return_paths=False):
        observed = HOURS[::spacing]
        emissions = np.zeros((T, len(self.x)))
        emissions[observed] = norm.logpdf(y[observed, None], loc=self.x)
        u_path, u = self.decode(emissions, False)
        c_path, c = self.decode(emissions, True)
        assert c <= u + 1e-10
        if check_torch:
            ll = model.build_1d_emission_loglike_partial(
                T, self.x, 1, 1, observed, y[observed])
            np.testing.assert_allclose(ll, emissions, rtol=0, atol=1e-12)
            cst = model.build_resource_budget_tensors_simplified(self.r, self.low, self.high)
            unc, vu, _ = model.viterbi_torch_unconstrained(self.pi, self.P, ll, debug=True)
            con, states, vc, _, _ = model.viterbi_torch_resource_budget_simplified(
                self.pi, self.P, ll, cst, debug=True)
            np.testing.assert_array_equal(unc, u_path)
            np.testing.assert_array_equal(con, c_path)
            np.testing.assert_array_equal(
                model.recover_cumulative_resource_path(states, self.low, cst['fail_index']),
                self.r[con].cumsum())
            np.testing.assert_allclose([u, c], [vu[-1].max().item(), vc[-1].max().item()],
                                       rtol=0, atol=1e-10)
        if return_paths:
            return u_path, c_path, u, c
        return u, c, c - u, excess(self.r[u_path].cumsum(), self.low, self.high).mean()


def continuous_posterior(low, high, order):
    """Approximate P(C) and P(r_1 > 0 | C) for the stationary Gaussian model.

    Use Gauss-Legendre quadrature on [-16,16], splitting at all resource jumps.
    The backward message gives the probability of meeting future bounds given
    the current budget and continuous state.
    """
    edges = np.array([-16, -3, -2, -1, 1, 2, 3, 16])
    nodes, weights = leggauss(order)
    half = np.diff(edges)[:, None] / 2
    x = (edges[:-1, None] + half * (nodes + 1)).ravel()
    w = (half * weights).ravel()
    r = np.trunc(x).clip(-LIMIT, LIMIT).astype(int)
    kernel = norm.pdf(x[None, :], loc=A * x[:, None]) * w
    beta = np.ones((high[-1] - low[-1] + 1, len(x)))
    for t in range(T - 1, 0, -1):
        budget = np.arange(low[t-1], high[t-1] + 1)[:, None]
        dest = budget + r - low[t]
        valid = (dest >= 0) & (dest < len(beta))
        future = beta[np.where(valid, dest, 0), np.arange(len(x))]
        beta = np.where(valid, future, 0) @ kernel.T
    valid = (low[0] <= r) & (r <= high[0])
    mass = norm.pdf(x[valid], scale=np.sqrt(VAR)) * w[valid]
    mass *= beta[r[valid] - low[0], np.flatnonzero(valid)]
    return mass.sum(), mass[r[valid] > 0].sum() / mass.sum()


def check_generation():
    # The first local transition has unit variance and is feasible for x > -1.
    print(f'Local simulator P(r_1 > 0) = {norm.sf(1) / norm.cdf(1):.8f}')
    center = np.round(CENTER, 12)
    low, high = np.floor(center - 2).astype(int), np.ceil(center + 2).astype(int)
    print('Hours affected by floor/ceil rounding',
          'lower', np.flatnonzero(LOW != low), 'upper', np.flatnonzero(HIGH != high))
    for label, lo, hi in [('Notebook', LOW, HIGH), ('Periodic', low, high)]:
        p, positive = continuous_posterior(lo, hi, 48)
        np.testing.assert_allclose([p, positive], continuous_posterior(lo, hi, 32),
                                   rtol=1e-9, atol=0)
        print(f'{label} bounds, continuous model P(C) = {p:.9g}, '
              f'P(r_1 > 0 | C) = {positive:.8f}')


def main():
    torch.set_num_threads(1)
    for decoder in (model.viterbi_torch_unconstrained,
                    model.viterbi_torch_resource_budget_simplified):
        print(decoder.__name__, 'accepts return_logprob',
              'return_logprob' in inspect.signature(decoder).parameters)
    grid = Grid()
    _, best = grid.decode(np.zeros((T, K)), False)
    for spacing in (12, 6):
        n = len(HOURS[::spacing])
        bound = best + n * norm.logpdf(0)
        print(f'{n} observations every {spacing} hours, joint log score <= {bound:.6f}')

    x, y, resource, budget = simulate(seed=67)
    assert not excess(budget).any()
    projected = grid.project_resources(x)
    changed = np.flatnonzero(projected != resource)
    violations = excess(projected.cumsum())
    print('Seed 67 projected changes at hours', changed, 'for x', x[changed])
    print('Projected violations at hours', np.flatnonzero(violations),
          'total excess', violations.sum())

    default = simulate()
    for original, repeated in zip(default, simulate()):
        np.testing.assert_array_equal(original, repeated)
    print('Default calls identical. Columns are unconstrained, constrained, '
          'gap (constrained minus unconstrained), time-averaged excess.')
    for label, obs in [('Default', default[1]), ('Seed 67', y)]:
        print(label, 'NumPy and Torch agree', np.array(grid.trial(obs, 12, check_torch=True)))
    check_generation()

    # Compare schedules on the same 100 trajectories, advancing the generator.
    rng = np.random.default_rng(67)
    results = {12: [], 6: []}
    changed_count = infeasible_count = 0
    for _ in range(100):
        x, y, resource, budget = simulate(seed=rng)
        assert not excess(budget).any()
        projected = grid.project_resources(x)
        changed_count += int((projected != resource).any())
        infeasible_count += int(excess(projected.cumsum()).any())
        for spacing, rows in results.items():
            rows.append(grid.trial(y, spacing))
    print(f'Of 100 feasible simulations, projection changed {changed_count} resource '
          f'paths and made {infeasible_count} paths infeasible.')
    for spacing, rows in results.items():
        data = np.array(rows)
        print(f'{spacing}-hour spacing, unconstrained violations in '
              f'{(data[:, -1] > 0).sum()}/{len(data)} paths')
        print('Mean', data.mean(axis=0), 'SD', data.std(axis=0))


if __name__ == '__main__':
    main()

"""Exact rejection sampling for the continuous AR(1) under all 72 budget bounds.

The proposal partitions the real line at each jump in the resource function.
Within each pair of cells, use an upper bound on the Gaussian transition mass.
The rejection step removes the approximation. The decoder grid is independent.
"""
import numpy as np
from scipy.special import ndtr, ndtri

A = 0.9
SIGMA = (1 - A**2)**-0.5
HOURS = np.arange(72)
# Resolve integer crossings before floor/ceil and reuse one complete day.
_center = np.round(6 - 4 * np.cos(2 * np.pi * (HOURS % 24) / 24), 12)
LOW = np.floor(_center - 2).astype(int)
HIGH = np.ceil(_center + 2).astype(int)


def units(x):
    return np.trunc(x).clip(-3, 3).astype(int)


def normal_mass(left, right):
    """Use symmetry to avoid subtracting two CDF values close to one."""
    return np.where(left >= 0, ndtr(-left) - ndtr(-right), ndtr(right) - ndtr(left))


class ConditionalAR:
    """Sample continuous paths with density proportional to p(x) 1{all bounds hold}."""

    def __init__(self, low=LOW, high=HIGH, bins_per_unit=20):
        self.low, self.high = low, high
        m = bins_per_unit
        self.edges = np.r_[-np.inf, np.arange(-7*m, 7*m + 1) / m, np.inf]
        left, right = self.edges[:-1], self.edges[1:]
        centers = (left + right) / 2
        self.change = units(centers)
        self.initial = normal_mass(left / SIGMA, right / SIGMA)

        # For each source cell i, the best possible Gaussian mean for entering
        # j is its midpoint projected onto the interval of attainable means.
        # An unbounded tail can remain in itself with supremum probability 1.
        mu = np.clip(centers, A * left[:, None], A * right[:, None])
        unbounded = ~np.isfinite(mu)
        mu[unbounded] = 0
        upper = normal_mass(left - mu, right - mu)
        upper[unbounded] = 1
        self.upper = upper

        # future[t][b-low[t-1], j] is the weight of valid continuations if
        # the incoming budget is b and we choose cell j at hour t.
        self.future = [None] * len(low)
        beta = np.ones((high[-1] - low[-1] + 1, len(left)))
        for t in reversed(range(len(low))):
            prev = np.arange(low[t-1], high[t-1]+1) if t else np.array([0])
            dest = prev[:, None] + self.change - low[t]
            valid = (dest >= 0) & (dest < len(beta))
            weights = beta[np.where(valid, dest, 0), np.arange(len(left))]
            self.future[t] = np.where(valid, weights, 0)
            if t:
                beta = np.einsum('bj,ij->bi', self.future[t], upper)
        self.envelope = self.initial @ self.future[0][0]

    def propose(self, rng, n):
        """Draw n complete proposals and retain the ones passing rejection."""
        x = np.empty((n, len(self.low)))
        budget = np.zeros(n, dtype=int)
        log_ratio = np.zeros(n)
        for t, continuation in enumerate(self.future):
            if t == 0:
                cdf = np.cumsum(self.initial * continuation[0])
                j = np.searchsorted(cdf, rng.random(n) * cdf[-1], side='right')
                mu, sd = 0., SIGMA
            else:
                weights = self.upper[j] * continuation[budget - self.low[t-1]]
                cdf = np.cumsum(weights, axis=1)
                if np.any(cdf[:, -1] <= 0):
                    raise ArithmeticError('No reachable continuation')
                draw = rng.random(n) * cdf[:, -1]
                prev_j = j
                j = (cdf <= draw[:, None]).sum(axis=1)
                mu, sd = A * x[:, t-1], 1.

            # Conditional on the chosen cell, use the actual previous x.
            left = (self.edges[j] - mu) / sd
            right = (self.edges[j+1] - mu) / sd
            mass = normal_mass(left, right)
            if t:
                ratio = mass / self.upper[prev_j, j]
                if np.any(ratio > 1 + 1e-11) or np.any(ratio <= 0):
                    raise ArithmeticError('Invalid rejection bound')
                log_ratio += np.log(ratio)
            sign = np.where(left >= 0, -1, 1)
            start = ndtr(np.where(left >= 0, -right, left))
            x[:, t] = mu + sd * sign * ndtri(start + rng.random(n) * mass)
            budget += self.change[j]
            if not np.all((self.edges[j] <= x[:, t]) & (x[:, t] < self.edges[j+1])):
                raise ArithmeticError('Truncated Gaussian left the chosen cell')
        # p(x) / proposal(x) = envelope * product(actual cell mass / upper).
        # Reject the entire path to preserve the relative weights of prefixes.
        return x[rng.random(n) < np.exp(log_ratio)]

    def sample(self, n, seed=67):
        paths, noise = [np.random.default_rng(s) for s in np.random.SeedSequence(seed).spawn(2)]
        blocks = []
        while sum(map(len, blocks)) < n:
            blocks.append(self.propose(paths, 256))
        x = np.concatenate(blocks)[:n]
        budget = units(x).cumsum(axis=1)
        assert np.all((self.low <= budget) & (budget <= self.high))
        return x, x + noise.standard_normal(x.shape)

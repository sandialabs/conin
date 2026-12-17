"""Sensitivity of P(C5 | y) to the observed genome length in the Table 5 HMM.

At each length, draw a new cohort conditional on C1–C4 and first end at T.
Score each genome under the original HMM using only the observed symbols,
including the terminal N. All lengths count that symbol.
"""
from pathlib import Path

import numpy as np

from audit_dna import DIS, END, ENH, PRO, SYMBOLS, Reference
from dna_algorithms import hmm2numpy


def _backward_cdf(chain, alpha):
    """CDF of predecessor i given successor j, reusable for all horizons."""
    # P(i | j, prefix feasible) is proportional to alpha[t, i] * A[i, j].
    cdf = np.cumsum(alpha[:-1, None, :] * chain.matrix.T, axis=-1)
    total = cdf[:, :, -1:].copy()
    # Rows with no incoming mass are unreachable in a valid backward draw.
    np.divide(cdf, total, out=cdf, where=total > 0)
    return cdf


def _draw(chain, cdf, length, n, rng):
    """Draw n paths by FFBS, ending in the unique terminal augmented state."""
    state = np.full(n, len(chain.k) - 1, dtype=int)
    paths = np.empty((n, length), dtype=np.int8)
    paths[:, -1] = chain.k[state]
    for t in reversed(range(length - 1)):
        state = (cdf[t, state] <= rng.random((n, 1))).sum(axis=1)
        paths[:, t] = chain.k[state]

    emission_cdf = chain.emission.cumsum(axis=1)
    emission_cdf[:, -1] = 1.
    obs = (emission_cdf[paths] <= rng.random((n, length, 1))).sum(axis=2)
    return paths, obs


def _posterior(params, obs):
    """Sum all HMM paths and the subset avoiding dis in two forward passes."""
    pi, transition, emission = params
    mass = pi * emission.T[obs[:, 0]]
    no_hit = mass.copy()
    no_hit[:, DIS] = 0
    for letter in obs[:, 1:].T:
        evidence = emission.T[letter]
        mass = (mass @ transition) * evidence
        no_hit = (no_hit @ transition) * evidence
        no_hit[:, DIS] = 0
        # Use a shared scale so the final mass ratio is preserved.
        scale = mass.sum(axis=1, keepdims=True)
        mass /= scale
        no_hit /= scale
    return 1. - no_hit.sum(axis=1) / mass.sum(axis=1)


def _check_batch(params, paths, obs):
    pi, transition, emission = params
    assert np.all(pi[paths[:, 0]] > 0)
    assert np.all(transition[paths[:, :-1], paths[:, 1:]] > 0)
    assert np.all(emission[paths, obs] > 0)
    assert np.all(paths[:, -1] == END) and not np.any(paths[:, :-1] == END)
    assert np.all(obs[:, -1] == SYMBOLS.index('N'))
    # Every nonterminal run start must be followed by two equal states.
    start = np.ones_like(paths[:, :-1], dtype=bool)
    start[:, 1:] = paths[:, 1:-1] != paths[:, :-2]
    i, t = np.nonzero(start)
    assert np.all(t + 2 < paths.shape[1] - 1)
    assert np.all((paths[i, t] == paths[i, t+1]) & (paths[i, t] == paths[i, t+2]))
    assert np.all((start & (paths[:, :-1] == DIS)).sum(axis=1) == 1)
    assert np.all((paths[:, :10] == PRO).any(axis=1))
    pro, dis, enh = [(paths == k).argmax(axis=1) for k in (PRO, DIS, ENH)]
    assert np.all((pro < dis) & (dis < enh))


def run_fixed_length(hmm, output_dir, seed=23, n=500, max_length=100):
    """Return lengths and an n-column matrix of unconstrained posteriors.

    Save fixed_length.npz with paths and observations indexed by length row,
    replicate and position. Codes index states and alphabet from zero. Padding
    after the terminal position is -1. Length-specific streams allow extending
    the sweep without changing existing samples.
    """
    if list(hmm.states) != ['pro', 'ex1', 'ex2', 'int', 'dis', 'enh', 'end'] or list(hmm.emits) != list(SYMBOLS):
        raise ValueError('Expected the Table 5 state and emission order')
    if n < 1 or max_length < 19:
        raise ValueError('Require n >= 1 and max_length >= 19')
    params = hmm2numpy(hmm)
    chain = Reference(params, unique=True)
    alpha, _ = chain.forward({}, max_length, deadline=10)
    # At least six runs of three bases are required before the terminal N.
    lengths = np.arange(19, max_length + 1)
    if np.any(alpha[lengths - 1, -1] <= 0):
        raise ValueError('A requested horizon has zero or underflowed probability')
    cdf = _backward_cdf(chain, alpha)
    posterior = np.empty((len(lengths), n))
    paths = np.full((*posterior.shape, max_length), -1, dtype=np.int8)
    observations = np.full_like(paths, -1)
    for i, length in enumerate(lengths):
        rng = np.random.default_rng([seed, int(length)])
        x, y = _draw(chain, cdf, length, n, rng)
        _check_batch(params, x, y)
        paths[i, :, :length] = x
        observations[i, :, :length] = y
        posterior[i] = _posterior(params, y)
    assert np.all((posterior >= 0) & (posterior <= 1))

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output_dir / 'fixed_length.npz', paths=paths,
                        observations=observations, states=hmm.states, alphabet=hmm.emits,
                        lengths=lengths, posterior=posterior, seed=seed, n=n, padding=-1)
    return lengths, posterior

"""A three-state HMM in which every transition and emission is possible.

The tests that compare constrained MAP solutions with brute force use it:
any hidden sequence can explain the evidence, so a constraint changes the
solution instead of making the query infeasible.  For every constraint the
tests check that it excludes the unconstrained solution for one of
:data:`EVIDENCE`, so that they test the constraint.
"""

import itertools
import math

from conin.algorithms.scoring import log_potential
from conin.graphical_models import HiddenMarkovModel

STATES = ["h0", "h1", "h2"]
EVIDENCE = [["o0", "o2", "o1", "o1", "o2"], ["o0", "o2", "o0", "o2", "o0"]]
"""Two observation sequences; the unconstrained solutions are
``h0 h1 h1 h1 h1`` and ``h0 h2 h2 h2 h0``."""

HMM = HiddenMarkovModel(
    start_probs={"h0": 0.5, "h1": 0.3, "h2": 0.2},
    transition_probs={
        ("h0", "h0"): 0.6,
        ("h0", "h1"): 0.25,
        ("h0", "h2"): 0.15,
        ("h1", "h0"): 0.2,
        ("h1", "h1"): 0.55,
        ("h1", "h2"): 0.25,
        ("h2", "h0"): 0.3,
        ("h2", "h1"): 0.1,
        ("h2", "h2"): 0.6,
    },
    emission_probs={
        ("h0", "o0"): 0.6,
        ("h0", "o1"): 0.3,
        ("h0", "o2"): 0.1,
        ("h1", "o0"): 0.2,
        ("h1", "o1"): 0.5,
        ("h1", "o2"): 0.3,
        ("h2", "o0"): 0.15,
        ("h2", "o1"): 0.25,
        ("h2", "o2"): 0.6,
    },
)


def best(predicate, observed):
    """``(best log potential, its sequence)`` of the sequences that satisfy ``predicate``.

    ``(-inf, None)`` if none does.
    """
    scored = [
        (log_potential(HMM, list(xs), observed=observed), xs)
        for xs in itertools.product(STATES, repeat=len(observed))
        if predicate(xs)
    ]
    return max(scored, default=(-math.inf, None))


def binds(predicate):
    """Whether ``predicate`` excludes the unconstrained solution for some evidence."""
    return any(not predicate(best(lambda xs: True, e)[1]) for e in EVIDENCE)

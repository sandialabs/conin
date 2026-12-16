"""Every family of the library constraints gives the brute-force MAP solution.

The constraints are on the hidden states of ``three_state_hmm``; each
family is solved by the methods that take it (smoek by all four).
"""

import itertools
import math

import pytest

import conin.constraints.library as L
from conin.algorithms.inference.query import map_query
from conin.algorithms.scoring import log_potential
from conin.config import default_mip_solver
from conin.constrained_models import ConstrainedGraphicalModel
from conin.examples.hidden_markov_model import three_state_hmm
from conin.tests.optional import needs_torch
from conin.util import try_import

with try_import() as pytoulbar2_available:
    import pytoulbar2  # noqa: F401

HMM = three_state_hmm()
A, B, C = list(HMM.hidden_states)
_O = list(HMM.observable_states)
OBSERVED = [_O[i % len(_O)] for i in [0, 2, 1, 1, 2]]

CONSTRAINTS = [
    L.state_count(A, at_least=1, at_most=2),
    L.final_state_is(B),
    L.state_at_time(C, time_step=1),
    L.forbid_transition(from_state=B, to_state=B),
    L.occurs_in_window(A, start=2, end=4),
    L.occurs_only_in_window(C, start=1, end=3),
    L.never_occurs_after(C, after_first=A),
    L.occurs_before(A, before_first=C),
    L.occurs_after(A, after_first=C),
    L.no_repeated_states(),
    L.states_in_contiguous_blocks(),
    L.state_count(A, at_least=2) | L.final_state_is(C),
    L.state_count(A, at_least=1, at_most=2)
    & L.forbid_transition(from_state=B, to_state=B),
    ~L.state_count(B, at_least=2),
    ~(L.state_count(A, at_least=2) | L.state_never_occurs(C)),
    L.exactly_one_of(
        L.state_never_occurs(A), L.state_never_occurs(B), L.state_never_occurs(C)
    ),
    L.implies(condition=L.state_occurs(A), consequence=L.final_state_is(B)),
]
METHODS = {
    "oracle": ["a_star"],
    "recursive": ["a_star"],
    "mvr": ["mvr_viterbi"],
    "factor_oracle": ["variable_elimination"],
    "smoek": ["variable_elimination", "a_star", "integer_program", "toulbar2"],
}


def _cases():
    for constraint in CONSTRAINTS:
        for family in constraint.families:
            for method in METHODS[family]:
                marks = []
                if method == "integer_program" and default_mip_solver is None:
                    marks.append(pytest.mark.skip(reason="No MIP solver"))
                if method == "toulbar2" and not pytoulbar2_available:
                    marks.append(pytest.mark.skip(reason="pytoulbar2 not installed"))
                if method == "mvr_viterbi":
                    marks.append(needs_torch)
                yield pytest.param(
                    constraint,
                    family,
                    method,
                    marks=marks,
                    id=f"{constraint.name}-{family}-{method}",
                )


def _best(constraint):
    scores = [
        log_potential(HMM, list(xs), observed=OBSERVED)
        for xs in itertools.product([A, B, C], repeat=len(OBSERVED))
        if constraint.holds(xs)
    ]
    return max(scores, default=-math.inf)


@pytest.mark.parametrize("constraint,family,method", list(_cases()))
def test_library_constraint_gives_the_brute_force_optimum(constraint, family, method):
    cmodel = ConstrainedGraphicalModel(HMM, constraints=[constraint.to(family)])
    results = map_query(cmodel, method=method, evidence=OBSERVED)
    best = _best(constraint)
    if best == -math.inf:
        assert results.solutions == ()
        return
    states = results.solution.states
    assert constraint.holds(states)
    assert log_potential(HMM, list(states), observed=OBSERVED) == pytest.approx(best)


@pytest.mark.parametrize("method", ["variable_elimination", "a_star"])
def test_distinct_in_smoek(method):
    # Three steps of three states, and evidence that some orders of them
    # can emit.
    observed = [_O[0], _O[0], _O[2]]
    constraint = L.no_repeated_states(states=[A, B, C])
    cmodel = ConstrainedGraphicalModel(HMM, constraints=[constraint.to("smoek")])
    states = map_query(cmodel, method=method, evidence=observed).solution.states
    assert sorted(states) == sorted([A, B, C])
    best = max(
        log_potential(HMM, list(xs), observed=observed)
        for xs in itertools.permutations([A, B, C])
    )
    assert log_potential(HMM, list(states), observed=observed) == pytest.approx(best)

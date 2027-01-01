"""Every family of the library constraints gives the brute-force MAP solution.

The constraints are on the hidden states of the HMM of :mod:`.mixing_hmm`;
each family is solved by the methods that take it (smoek by all four), for
two evidence sequences.
"""

import math

import pytest

import conin.constraints.library as L
from conin.constraints import And, Implies, Not, Or, Xor
from conin.algorithms.map.full_map.query import fmap_query
from conin.algorithms.scoring import log_potential
from conin.constrained_models import ConstrainedGraphicalModel
from conin.tests.optional import needs_mip, needs_torch
from conin.util import try_import

from .mixing_hmm import EVIDENCE, HMM, STATES, best, binds

with try_import() as pytoulbar2_available:
    import pytoulbar2  # noqa: F401

A, B, C = STATES

CONSTRAINTS = [
    L.state_count(B, at_least=1, at_most=2),
    L.final_state_is(C),
    L.state_at_time(C, time_step=1),
    L.forbid_transition(from_state=B, to_state=B),
    L.occurs_in_window(A, start=2, end=4),
    L.occurs_only_in_window(B, start=1, end=3),
    L.never_occurs_after(B, after_first=A),
    L.occurs_before(C, before_first=B),
    L.occurs_after(C, after_first=B),
    L.no_repeated_states(states=STATES),  # infeasible for 5 steps
    L.states_in_contiguous_blocks(),
    Or(L.state_count(A, at_least=2), L.final_state_is(C)),
    And(
        L.state_count(B, at_least=1, at_most=2),
        L.forbid_transition(from_state=A, to_state=B),
    ),
    Not(L.state_count(B, at_least=2)),
    Not(Or(L.state_count(A, at_least=2), L.state_never_occurs(C))),
    Xor(L.state_never_occurs(A), L.final_state_is(A)),
    Implies(L.state_occurs(A), L.final_state_is(C)),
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
                if method == "integer_program":
                    marks.append(needs_mip)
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


@pytest.mark.parametrize("constraint", CONSTRAINTS, ids=lambda c: c.name)
def test_every_constraint_changes_a_solution(constraint):
    assert binds(constraint.holds)


@pytest.mark.parametrize("constraint,family,method", list(_cases()))
@pytest.mark.parametrize("observed", EVIDENCE, ids=["evidence0", "evidence1"])
def test_library_constraint_gives_the_brute_force_optimum(
    constraint, family, method, observed
):
    cmodel = ConstrainedGraphicalModel(HMM, constraints=[constraint.to(family)])
    results = fmap_query(cmodel, method=method, evidence=observed)
    optimum, _ = best(constraint.holds, observed)
    if optimum == -math.inf:
        assert results.solutions == ()
        return
    states = results.solution.states
    assert constraint.holds(states)
    assert log_potential(HMM, list(states), observed=observed) == pytest.approx(optimum)


def _direct_cases():
    methods = {m for ms in METHODS.values() for m in ms}
    for constraint in CONSTRAINTS:
        families = constraint.families
        for method in sorted(methods):
            if not any(method in METHODS[f] for f in families):
                continue
            marks = []
            if method == "integer_program":
                marks.append(needs_mip)
            if method == "toulbar2" and not pytoulbar2_available:
                marks.append(pytest.mark.skip(reason="pytoulbar2 not installed"))
            if method == "mvr_viterbi":
                marks.append(needs_torch)
            yield pytest.param(
                constraint, method, marks=marks, id=f"{constraint.name}-{method}"
            )


@pytest.mark.parametrize("constraint,method", list(_direct_cases()))
def test_library_constraint_used_directly_gives_the_brute_force_optimum(
    constraint, method
):
    # The model takes the library constraint itself; each method writes it
    # in a family it accepts.
    observed = EVIDENCE[0]
    cmodel = ConstrainedGraphicalModel(HMM, constraints=[constraint])
    results = fmap_query(cmodel, method=method, evidence=observed)
    optimum, _ = best(constraint.holds, observed)
    if optimum == -math.inf:
        assert results.solutions == ()
        return
    states = results.solution.states
    assert constraint.holds(states)
    assert log_potential(HMM, list(states), observed=observed) == pytest.approx(optimum)


@pytest.mark.parametrize("method", ["variable_elimination", "a_star"])
def test_library_constraints_mix_with_constraints_of_a_family(method):
    # A smoek constraint and a library one: the library constraint is
    # written in a family that the method accepts together with smoek.
    observed = EVIDENCE[0]
    final = L.final_state_is(C)
    count = L.state_count(B, at_least=1, at_most=2)
    cmodel = ConstrainedGraphicalModel(HMM, constraints=[count.to("smoek"), final])
    states = fmap_query(cmodel, method=method, evidence=observed).solution.states
    optimum, _ = best(lambda xs: final.holds(xs) and count.holds(xs), observed)
    assert log_potential(HMM, list(states), observed=observed) == pytest.approx(optimum)


@pytest.mark.parametrize("method", ["variable_elimination", "a_star"])
def test_distinct_in_smoek(method):
    # Three steps of three states: no_repeated_states is feasible.
    observed = EVIDENCE[0][:3]
    constraint = L.no_repeated_states(states=STATES)
    cmodel = ConstrainedGraphicalModel(HMM, constraints=[constraint.to("smoek")])
    states = fmap_query(cmodel, method=method, evidence=observed).solution.states
    assert sorted(states) == STATES
    optimum, _ = best(constraint.holds, observed)
    assert log_potential(HMM, list(states), observed=observed) == pytest.approx(optimum)

"""Logical combinations of pyomo and smoek constraints give the brute-force optimum.

The combinations are written once as predicates on the hidden states of
the HMM of :mod:`.mixing_hmm` and once in each linear family; every method that takes
the family must find the best sequence that satisfies the predicate.
(Combinations of library constraints are tested in
``test_library_constraints.py``.)
"""

import pyomo.environ as pe
import pytest

from conin.algorithms.map.full_map.query import fmap_query
from conin.algorithms.scoring import log_potential
from conin.constrained_models import ConstrainedGraphicalModel
from conin.constraints import (
    Toulbar2Constraint,
    And,
    Implies,
    Not,
    Or,
    Xor,
    pyomo_constraint_fn,
    smoek_constraint_fn,
    smoek_to_pyomo,
)
from conin.exceptions import InvalidInputError
from conin.util import try_import
from conin.tests.optional import needs_mip

with try_import() as pytoulbar2_available:
    import pytoulbar2  # noqa: F401
with try_import() as smoek_available:
    import smoek

from .mixing_hmm import EVIDENCE, HMM, STATES, best, binds

A, B, C = STATES
OBSERVED = EVIDENCE[0]

needs_toulbar2 = pytest.mark.skipif(
    not pytoulbar2_available, reason="pytoulbar2 not installed"
)
needs_smoek = pytest.mark.skipif(not smoek_available, reason="smoek not installed")


# The basic constraints: (predicate on the sequence, pyomo, smoek).
def _count(state, at_least):
    @pyomo_constraint_fn(name=f"count_{state}")
    def pyomo_form(M, data):
        M.c = pe.Constraint(expr=sum(M.V("H", t, state) for t in data.T) >= at_least)

    @smoek_constraint_fn(name=f"count_{state}")
    def smoek_form(M, data):
        return sum(M.V("H", t, state) for t in data.T) >= at_least

    return (lambda xs: list(xs).count(state) >= at_least, pyomo_form, smoek_form)


def _last(state):
    @pyomo_constraint_fn(name=f"last_{state}")
    def pyomo_form(M, data):
        M.c = pe.Constraint(expr=M.V("H", data.T[-1], state) == 1)

    @smoek_constraint_fn(name=f"last_{state}")
    def smoek_form(M, data):
        return M.V("H", data.T[-1], state) == 1

    return (lambda xs: xs[-1] == state, pyomo_form, smoek_form)


def _two_sided(state):
    # Two constraints in one part: 1 <= count <= 2.
    @pyomo_constraint_fn(name=f"one_or_two_{state}")
    def pyomo_form(M, data):
        total = sum(M.V("H", t, state) for t in data.T)
        M.lo = pe.Constraint(expr=total >= 1)
        M.hi = pe.Constraint(expr=total <= 2)

    @smoek_constraint_fn(name=f"one_or_two_{state}")
    def smoek_form(M, data):
        total = sum(M.V("H", t, state) for t in data.T)
        return [total >= 1, total <= 2]

    return (lambda xs: 1 <= list(xs).count(state) <= 2, pyomo_form, smoek_form)


A3, LAST_B, LAST_C, ONE_OR_TWO_B = _count(A, 3), _last(B), _last(C), _two_sided(B)
B3, ONE_OR_TWO_A = _count(B, 3), _two_sided(A)


def _combine(op, *parts):
    """``(predicate, pyomo combination, smoek combination)``."""
    tests = [p[0] for p in parts]
    predicate = {
        "or": lambda xs: any(t(xs) for t in tests),
        "and": lambda xs: all(t(xs) for t in tests),
        "xor": lambda xs: sum(t(xs) for t in tests) == 1,
        "not": lambda xs: not tests[0](xs),
        "implies": lambda xs: (not tests[0](xs)) or tests[1](xs),
    }[op]
    build = {
        "or": Or,
        "and": And,
        "xor": Xor,
        "not": Not,
        "implies": Implies,
    }[op]
    return (
        predicate,
        build(*[p[1] for p in parts]),
        build(*[p[2] for p in parts]),
    )


CASES = {
    "or": _combine("or", A3, LAST_B),
    "xor": _combine("xor", A3, LAST_B, LAST_C),
    "not": _combine("not", B3),
    "not_two_sided": _combine("not", ONE_OR_TWO_A),
    "implies": _combine("implies", LAST_B, A3),
    "not_or": _combine("not", _combine("or", LAST_B, LAST_C)),
    "or_of_and": _combine("or", _combine("and", A3, LAST_B), LAST_C),
    "not_xor": _combine("not", _combine("xor", LAST_B, ONE_OR_TWO_B)),
    "not_and": _combine("not", _combine("and", _count(A, 1), _last(B))),
}
MARKS = {"integer_program": [needs_mip], "toulbar2": [needs_toulbar2]}
FAMILY_METHODS = [
    pytest.param(family, method, marks=MARKS.get(method, []), id=f"{family}-{method}")
    for family, method in [
        ("pyomo", "integer_program"),
        ("smoek", "integer_program"),
        ("smoek", "toulbar2"),
        ("smoek", "variable_elimination"),
        ("smoek", "a_star"),
    ]
]


@pytest.mark.parametrize("case", sorted(CASES))
def test_every_combination_changes_a_solution(case):
    assert binds(CASES[case][0])


@needs_smoek
@pytest.mark.parametrize("case", sorted(CASES))
@pytest.mark.parametrize("family,method", FAMILY_METHODS)
@pytest.mark.parametrize("observed", EVIDENCE, ids=["evidence0", "evidence1"])
def test_combination_gives_the_brute_force_optimum(case, family, method, observed):
    predicate, pyomo_form, smoek_form = CASES[case]
    constraint = pyomo_form if family == "pyomo" else smoek_form
    cmodel = ConstrainedGraphicalModel(HMM, constraints=[constraint])
    results = fmap_query(cmodel, method=method, evidence=observed)
    states = results.solution.states
    assert predicate(states)
    assert log_potential(HMM, list(states), observed=observed) == pytest.approx(
        best(predicate, observed)[0]
    )


@needs_mip
def test_negate_of_a_fractional_bound():
    # count <= 3.5 is count <= 3, so its negation is count >= 4 (and the
    # unconstrained solution has four B).
    @pyomo_constraint_fn
    def at_most_three_and_a_half(M, data):
        M.c = pe.Constraint(expr=sum(M.V("H", t, B) for t in data.T) <= 3.5)

    cmodel = ConstrainedGraphicalModel(HMM, constraints=[Not(at_most_three_and_a_half)])
    states = fmap_query(cmodel, method="integer_program", evidence=OBSERVED)
    optimum, _ = best(lambda xs: list(xs).count(B) >= 4, OBSERVED)
    assert log_potential(
        HMM, list(states.solution.states), observed=OBSERVED
    ) == pytest.approx(optimum)


@needs_mip
def test_negate_rejects_fractional_coefficients():
    @pyomo_constraint_fn
    def half(M, data):
        M.c = pe.Constraint(expr=0.5 * M.V("H", 0, A) <= 0.25)

    cmodel = ConstrainedGraphicalModel(HMM, constraints=[Not(half)])
    with pytest.raises(InvalidInputError, match="integer coefficients"):
        fmap_query(cmodel, method="integer_program", evidence=OBSERVED)


@needs_smoek
@needs_mip
def test_negate_rejects_parts_with_their_own_variables():
    @smoek_constraint_fn
    def with_aux(M, data):
        M.z = smoek.binary_variable()
        return M.z + M.V("H", 0, A) >= 1

    cmodel = ConstrainedGraphicalModel(HMM, constraints=[Not(with_aux)])
    with pytest.raises(InvalidInputError, match="its own variables"):
        fmap_query(cmodel, method="integer_program", evidence=OBSERVED)


@needs_smoek
@needs_mip
def test_negating_a_constraint_without_constraints_is_infeasible():
    @smoek_constraint_fn
    def nothing(M, data):
        return []

    cmodel = ConstrainedGraphicalModel(HMM, constraints=[Not(nothing)])
    results = fmap_query(cmodel, method="integer_program", evidence=OBSERVED)
    assert results.solutions == ()


@needs_toulbar2
def test_And_of_toulbar2_constraints_applies_both():
    def last_is(state):
        def func(model, data):
            index, value, _ = model.V("H", data.T[-1], state)
            model.AddFunction(
                [index],
                [0 if s == state else float("inf") for s in model.states[index]],
            )

        return Toulbar2Constraint(func=func, name=f"last_{state}")

    for constraint, expected in [
        (And(last_is(B)), B),
        (And(last_is(C), last_is(C)), C),
    ]:
        cmodel = ConstrainedGraphicalModel(HMM, constraints=[constraint])
        results = fmap_query(cmodel, method="toulbar2", evidence=OBSERVED)
        assert results.solution.states[-1] == expected


@needs_smoek
@pytest.mark.parametrize("family,method", FAMILY_METHODS)
def test_two_combinations_on_one_model(family, method):
    k = 1 if family == "pyomo" else 2
    first, second = CASES["or"], CASES["xor"]
    cmodel = ConstrainedGraphicalModel(HMM, constraints=[first[k], second[k]])
    results = fmap_query(cmodel, method=method, evidence=OBSERVED)
    both = lambda xs: first[0](xs) and second[0](xs)  # noqa: E731
    states = results.solution.states
    assert both(states)
    assert log_potential(HMM, list(states), observed=OBSERVED) == pytest.approx(
        best(both, OBSERVED)[0]
    )


@needs_smoek
@needs_mip
@pytest.mark.parametrize("case", sorted(CASES))
@pytest.mark.parametrize("observed", EVIDENCE, ids=["evidence0", "evidence1"])
def test_smoek_constraints_written_as_pyomo_give_the_same_optimum(case, observed):
    predicate, _, smoek_form = CASES[case]
    cmodel = ConstrainedGraphicalModel(HMM, constraints=[smoek_to_pyomo(smoek_form)])
    assert cmodel.constraints[0].family == "pyomo"
    states = fmap_query(cmodel, method="integer_program", evidence=observed)
    assert predicate(states.solution.states)
    assert log_potential(
        HMM, list(states.solution.states), observed=observed
    ) == pytest.approx(best(predicate, observed)[0])


@needs_smoek
@needs_mip
@pytest.mark.parametrize(
    "build,expected",
    [
        (lambda: Or(A3[2], LAST_B[1]), lambda xs: A3[0](xs) or LAST_B[0](xs)),
        (
            lambda: Xor(A3[1], LAST_B[2], LAST_C[2]),
            lambda xs: A3[0](xs) + LAST_B[0](xs) + LAST_C[0](xs) == 1,
        ),
        (
            lambda: Not(And(_count(A, 1)[2], LAST_B[1])),
            lambda xs: not (A in xs and LAST_B[0](xs)),
        ),
    ],
    ids=["or", "xor", "not_and"],
)
@pytest.mark.parametrize("observed", EVIDENCE, ids=["evidence0", "evidence1"])
def test_combinations_of_smoek_and_pyomo_constraints(build, expected, observed):
    constraint = build()
    assert constraint.family == "pyomo"
    assert binds(expected)
    cmodel = ConstrainedGraphicalModel(HMM, constraints=[constraint])
    states = fmap_query(cmodel, method="integer_program", evidence=observed)
    assert expected(states.solution.states)
    assert log_potential(
        HMM, list(states.solution.states), observed=observed
    ) == pytest.approx(best(expected, observed)[0])


def _mixed_cases():
    import conin.constraints.library as L

    final_c = L.final_state_is(C)
    count_a = _count(A, 2)
    for family, index, methods in [
        ("pyomo", 1, ["integer_program"]),
        ("smoek", 2, ["integer_program", "toulbar2", "variable_elimination", "a_star"]),
    ]:
        for method in methods:
            marks = [needs_smoek]
            if method == "integer_program":
                marks.append(needs_mip)
            if method == "toulbar2":
                marks.append(needs_toulbar2)
            yield pytest.param(
                lambda i=index: Or(count_a[i], final_c),
                lambda xs: count_a[0](xs) or final_c.holds(xs),
                method,
                marks=marks,
                id=f"{family}-{method}",
            )


@pytest.mark.parametrize("build,expected,method", list(_mixed_cases()))
def test_combinations_with_library_constraints(build, expected, method):
    # The library part is written in the family of the other part.
    assert binds(expected)
    cmodel = ConstrainedGraphicalModel(HMM, constraints=[build()])
    states = fmap_query(cmodel, method=method, evidence=OBSERVED).solution.states
    assert expected(states)
    assert log_potential(HMM, list(states), observed=OBSERVED) == pytest.approx(
        best(expected, OBSERVED)[0]
    )

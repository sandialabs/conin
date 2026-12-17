"""The logical combinations of constraints of one family (conin.constraints.logic).

Solving combinations is tested with the inference methods
(``conin/algorithms/inference/tests/test_logic_constraints.py``); these
tests check the combinations themselves.
"""

import itertools

import pytest

from conin.constraints import (
    FactorOracleConstraint,
    OracleConstraint,
    RecursiveConstraint,
    Toulbar2Constraint,
    all_of,
    any_of,
    exactly_one_of,
    implies,
    mvr_constraint_fn,
    negate,
    pyomo_constraint_fn,
)
from conin.constraints.logic_ops import reduce
from conin.constraints.mvr.tests.mvr_builders import make_reach_mvr, mvr_accepts
from conin.exceptions import InvalidInputError


def _oracle(name, func):
    return OracleConstraint(func=func, name=name)


HAS_A = _oracle("has_a", lambda s: "a" in s.values())
HAS_B = _oracle("has_b", lambda s: "b" in s.values())
SEQS = [{0: x, 1: y} for x in "abc" for y in "abc"]


@pytest.mark.parametrize(
    "build,expected",
    [
        (lambda: all_of(HAS_A, HAS_B), lambda a, b: a and b),
        (lambda: any_of(HAS_A, HAS_B), lambda a, b: a or b),
        (lambda: exactly_one_of(HAS_A, HAS_B), lambda a, b: a != b),
        (lambda: negate(HAS_A), lambda a, b: not a),
        (lambda: implies(condition=HAS_A, consequence=HAS_B), lambda a, b: b or not a),
        (lambda: negate(any_of(HAS_A, negate(HAS_B))), lambda a, b: not a and b),
    ],
)
def test_oracle_combinations(build, expected):
    c = build()
    assert isinstance(c, OracleConstraint)
    for s in SEQS:
        assert c(s) == expected(HAS_A(s), HAS_B(s)), s


def test_names_repeat_the_call():
    assert any_of(HAS_A, HAS_B).name == "any_of(has_a, has_b)"
    assert negate(HAS_A).name == "negate(has_a)"
    assert (
        implies(condition=HAS_A, consequence=HAS_B).name
        == "implies(condition=has_a, consequence=has_b)"
    )
    assert any_of(HAS_A, HAS_B, name="mine").name == "mine"


def test_oracle_partial_functions_prune_only_and_or():
    never = OracleConstraint(
        func=lambda s: False, partial_func=lambda T, s: False, name="never"
    )
    assert not all_of(never, HAS_A).partial_func(3, {0: "a"})
    assert any_of(never, HAS_A).partial_func(3, {0: "a"})
    assert negate(never).partial_func(3, {0: "a"})


def test_factor_oracle_combination_takes_the_union_of_the_scopes():
    x1 = FactorOracleConstraint(func=lambda s: s["X"] == 1, nodes=["X"], name="x1")
    y1 = FactorOracleConstraint(func=lambda s: s["Y"] == 1, nodes=["Y"], name="y1")
    c = any_of(x1, y1)
    assert isinstance(c, FactorOracleConstraint)
    assert sorted(c.nodes) == ["X", "Y"]
    assert c({"X": 0, "Y": 1}) and not c({"X": 0, "Y": 0})
    dynamic = FactorOracleConstraint(
        func=lambda s, d: True, nodes=lambda data: data, name="dynamic"
    )
    assert list(all_of(x1, dynamic).nodes(["Z"])) == ["X", "Z"]


def test_recursive_combination_runs_the_parts_together():
    def count(state):
        return RecursiveConstraint(
            initial=lambda x: int(x == state),
            update=lambda n, x: n + int(x == state),
            feasible=lambda n: n >= 1,
            name=f"has_{state}",
        )

    c = exactly_one_of(count("a"), count("b"))
    assert isinstance(c, RecursiveConstraint)
    for xs in ["aa", "ab", "bc", "cc"]:
        s = c.initial(xs[0])
        for x in xs[1:]:
            s = c.update(s, x)
        assert c.feasible(s) == (("a" in xs) != ("b" in xs)), xs


def test_mvr_combination():
    hidden = ["a", "b", "c"]
    reach_a = mvr_constraint_fn(
        lambda hmm: make_reach_mvr(hidden_states=hidden, target_state="a"),
        name="reach_a",
    )
    reach_b = mvr_constraint_fn(
        lambda hmm: make_reach_mvr(hidden_states=hidden, target_state="b"),
        name="reach_b",
    )
    for build, expected in [
        (any_of, lambda a, b: a or b),
        (exactly_one_of, lambda a, b: a != b),
        (lambda x, y: negate(all_of(x, y)), lambda a, b: not (a and b)),
    ]:
        mvr = build(reach_a, reach_b)(_HMM)
        for xs in itertools.product(hidden, repeat=3):
            assert mvr_accepts(mvr, xs, 3) == expected("a" in xs, "b" in xs), xs


class _HiddenStates:
    hidden_states = ["a", "b", "c"]


_HMM = _HiddenStates()


def test_combinations_need_one_family():
    pyomo_part = pyomo_constraint_fn(lambda model: None, name="p")
    with pytest.raises(InvalidInputError, match="one family"):
        any_of(HAS_A, pyomo_part)
    with pytest.raises(InvalidInputError, match="combines constraints"):
        any_of(HAS_A, "has_b")
    with pytest.raises(InvalidInputError, match="at least one"):
        any_of()


def test_toulbar2_constraints_take_only_all_of():
    t = Toulbar2Constraint(func=lambda model: None, name="t")
    assert isinstance(all_of(t, t), Toulbar2Constraint)
    with pytest.raises(InvalidInputError, match="smoek"):
        any_of(t, t)


def test_operators_on_assignments():
    assert reduce("xor", [True, True]) is False
    assert reduce("not", [False]) is True

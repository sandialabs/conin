"""The logical combinations of constraints of one family (conin.constraints.logic).

Solving combinations is tested with the inference methods
(``conin/algorithms/map/full_map/tests/test_logic_constraints.py``); these
tests check the combinations themselves.
"""

import itertools

import pytest

from conin.constraints import (
    FactorOracleConstraint,
    OracleConstraint,
    RecursiveConstraint,
    Toulbar2Constraint,
    And,
    Implies,
    mvr_constraint_fn,
    Not,
    Or,
    Xor,
    pyomo_constraint_fn,
    smoek_constraint_fn,
    smoek_to_pyomo,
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
        (lambda: And(HAS_A, HAS_B), lambda a, b: a and b),
        (lambda: Or(HAS_A, HAS_B), lambda a, b: a or b),
        (lambda: Xor(HAS_A, HAS_B), lambda a, b: a != b),
        (lambda: Not(HAS_A), lambda a, b: not a),
        (lambda: Implies(HAS_A, HAS_B), lambda a, b: b or not a),
        (lambda: Not(Or(HAS_A, Not(HAS_B))), lambda a, b: not a and b),
    ],
)
def test_oracle_combinations(build, expected):
    c = build()
    assert isinstance(c, OracleConstraint)
    for s in SEQS:
        assert c(s) == expected(HAS_A(s), HAS_B(s)), s


def test_names_repeat_the_call():
    assert Or(HAS_A, HAS_B).name == "Or(has_a, has_b)"
    assert Not(HAS_A).name == "Not(has_a)"
    assert Implies(HAS_A, HAS_B).name == "Implies(has_a, has_b)"
    assert Or(HAS_A, HAS_B, name="mine").name == "mine"


def test_oracle_partial_functions_prune_only_and_or():
    never = OracleConstraint(
        func=lambda s: False, partial_func=lambda T, s: False, name="never"
    )
    assert not And(never, HAS_A).partial_func(3, {0: "a"})
    assert Or(never, HAS_A).partial_func(3, {0: "a"})
    assert Not(never).partial_func(3, {0: "a"})


def test_factor_oracle_combination_takes_the_union_of_the_scopes():
    x1 = FactorOracleConstraint(func=lambda s: s["X"] == 1, nodes=["X"], name="x1")
    y1 = FactorOracleConstraint(func=lambda s: s["Y"] == 1, nodes=["Y"], name="y1")
    c = Or(x1, y1)
    assert isinstance(c, FactorOracleConstraint)
    assert sorted(c.nodes) == ["X", "Y"]
    assert c({"X": 0, "Y": 1}) and not c({"X": 0, "Y": 0})
    dynamic = FactorOracleConstraint(
        func=lambda s, d: True, nodes=lambda data: data, name="dynamic"
    )
    assert list(And(x1, dynamic).nodes(["Z"])) == ["X", "Z"]


def test_recursive_combination_runs_the_parts_together():
    def count(state):
        return RecursiveConstraint(
            initial=lambda x: int(x == state),
            update=lambda n, x: n + int(x == state),
            feasible=lambda n: n >= 1,
            name=f"has_{state}",
        )

    c = Xor(count("a"), count("b"))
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
        (Or, lambda a, b: a or b),
        (Xor, lambda a, b: a != b),
        (lambda x, y: Not(And(x, y)), lambda a, b: not (a and b)),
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
        Or(HAS_A, pyomo_part)
    smoek_part = smoek_constraint_fn(lambda model: [], name="s")
    mixed = Or(pyomo_part, smoek_part)
    assert mixed.family == "pyomo"
    assert mixed.name == "Or(p, s)"
    with pytest.raises(InvalidInputError, match="smoek_to_pyomo takes"):
        smoek_to_pyomo(pyomo_part)
    with pytest.raises(InvalidInputError, match="combines constraints"):
        Or(HAS_A, "has_b")
    with pytest.raises(InvalidInputError, match="at least one"):
        Or()


def test_toulbar2_constraints_take_only_And():
    t = Toulbar2Constraint(func=lambda model: None, name="t")
    assert isinstance(And(t, t), Toulbar2Constraint)
    with pytest.raises(InvalidInputError, match="smoek"):
        Or(t, t)


def test_operators_on_assignments():
    assert reduce("xor", [True, True]) is False
    assert reduce("not", [False]) is True


def test_library_parts_are_written_in_the_family_of_the_others():
    import conin.constraints.library as L

    ends_in_a = L.final_state_is("a")
    mixed = Or(HAS_B, ends_in_a)
    assert mixed.family == "oracle"
    for seq in SEQS:
        assert mixed(seq) == ("b" in seq.values() or seq[1] == "a")
    smoek_part = smoek_constraint_fn(lambda model: [], name="s")
    assert Or(smoek_part, ends_in_a).family == "smoek"
    pyomo_part = pyomo_constraint_fn(lambda model: None, name="p")
    assert Or(pyomo_part, ends_in_a).family == "pyomo"
    # A library constraint with no form in the others' family is rejected.
    t = Toulbar2Constraint(func=lambda model: None, name="t")
    with pytest.raises(InvalidInputError, match="cannot be written in the family"):
        And(t, ends_in_a)
    with pytest.raises(InvalidInputError, match="cannot be written in the family"):
        Or(smoek_part, L.states_in_contiguous_blocks())

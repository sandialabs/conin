"""Tests of conin.constraints.library."""

import itertools

import pytest

import conin.constraints.library as L
from conin.constraints.mvr.base import HomMVR
from conin.examples.hidden_markov_model import three_state_hmm
from conin.exceptions import InvalidInputError


def _d(seq):
    """Convert a list to a dict with integer indices as keys."""
    return {i: v for i, v in enumerate(seq)}


class O:  # noqa: E742
    """The oracle form of a library constraint, remembering the constraint."""

    def __init__(self, constraint):
        self.library = constraint
        self.oracle = constraint.to("oracle")
        self.partial_func = self.oracle.partial_func

    def __call__(self, states):
        return self.oracle(states)


def OL(factory, *args, **kwargs):
    return O(factory(*args, **kwargs))


def lib(oracle):
    return oracle.library


class TestOracleForm:
    """The oracle forms, on the cases of the old oracle library's tests."""

    def test_all_dif(self):
        assert O(L.no_repeated_states())(_d([1, 2]))
        assert not O(L.no_repeated_states())(_d([1, 1]))
        assert O(L.no_repeated_states())(_d([]))

        assert O(L.no_repeated_states()).partial_func(3, _d([1, 2]))
        assert not O(L.no_repeated_states()).partial_func(3, _d([1, 1]))
        assert O(L.no_repeated_states()).partial_func(0, _d([]))

    def test_always_appears_before(self):
        constraint = O(L.never_occurs_after(1, after_first=2))
        assert O(L.never_occurs_after(1, after_first=2))(_d([1, 2]))
        assert constraint(_d([0, 1]))
        assert constraint(_d([2, 2]))
        assert not constraint(_d([2, 1]))
        assert not constraint(_d([1, 0, 2, 1]))

        assert constraint.partial_func(3, _d([1, 2]))
        assert constraint.partial_func(3, _d([0, 1]))
        assert constraint.partial_func(3, _d([2, 2]))
        assert not constraint.partial_func(3, _d([2, 1]))
        assert not constraint.partial_func(4, _d([1, 0, 2, 1]))

    def test_appears_at_least_once_before(self):
        constraint = O(L.occurs_before(1, before_first=2))
        assert O(L.occurs_before(1, before_first=2))(_d([1, 2]))
        assert constraint(_d([0, 0, 1]))
        assert not constraint(_d([2, 2]))
        assert not constraint(_d([2, 1]))
        assert constraint(_d([0, 1, 2, 1]))
        assert constraint(_d([0, 0, 0]))

        assert constraint.partial_func(3, _d([1, 2]))
        assert constraint.partial_func(3, _d([0, 1]))
        assert not constraint.partial_func(3, _d([2, 2]))
        assert not constraint.partial_func(3, _d([2, 1]))
        assert constraint.partial_func(5, _d([1, 0, 2, 1]))

    def test_always_appears_after(self):
        constraint = O(L.never_occurs_after(1, after_first=2))
        assert O(L.never_occurs_after(1, after_first=2))(_d([1, 2]))
        assert constraint(_d([0, 1]))
        assert constraint(_d([2, 2]))
        assert not constraint(_d([2, 1]))
        assert not constraint(_d([1, 0, 2, 1]))

        assert constraint.partial_func(3, _d([1, 2]))
        assert constraint.partial_func(3, _d([0, 1]))
        assert constraint.partial_func(3, _d([2, 2]))
        assert not constraint.partial_func(3, _d([2, 1]))
        assert not constraint.partial_func(5, _d([1, 0, 2, 1]))

    def test_appears_at_least_once_after(self):
        constraint = O(L.occurs_after(1, after_first=2))
        assert not O(L.occurs_after(1, after_first=2))(_d([1, 2]))
        assert constraint(_d([0, 1]))
        assert not constraint(_d([2, 2]))
        assert constraint(_d([2, 1]))
        assert constraint(_d([1, 0, 2, 1]))

        # Should always be true
        assert constraint.partial_func(3, _d([1, 2]))
        assert constraint.partial_func(3, _d([0, 1]))
        assert constraint.partial_func(3, _d([2, 2]))
        assert constraint.partial_func(3, _d([2, 1]))
        assert constraint.partial_func(5, _d([1, 0, 2, 1]))

    def test_citation(self):
        constraint = O(L.states_in_contiguous_blocks())
        assert constraint(_d([]))
        assert constraint(_d([1, 1, 1, 2, 2, 2, 7, 7]))
        assert not constraint(_d([1, 2, 2, 7, 7, 7, 7, 1]))

        assert constraint.partial_func(2, _d([]))
        assert constraint.partial_func(10, _d([1, 1, 1, 2, 2, 2, 7, 7]))
        assert not constraint.partial_func(10, _d([1, 2, 2, 7, 7, 7, 7, 1]))

    def test_has_minimum_number_of_occurrences(self):
        constraint = O(L.state_count("h", at_least=2))
        assert not constraint(_d([]))
        assert not constraint(_d([1, 2, "h", 1, 2]))
        assert constraint(_d(["h", "h"]))
        assert constraint(_d([1, 2, 1, 2, "h", "h", "h"]))

        assert not constraint.partial_func(1, _d([]))
        assert constraint.partial_func(10, _d([1, 2, "h", 1, 2]))
        assert constraint.partial_func(11, _d(["h", "h"]))
        assert constraint.partial_func(12, _d([1, 2, 1, 2, "h", "h", "h"]))

    def test_has_maximum_number_of_occurrences(self):
        constraint = O(L.state_count("h", at_most=2))
        assert constraint(_d([]))
        assert constraint(_d([1, 2, "h", 1, 2]))
        assert constraint(_d(["h", "h"]))
        assert not constraint(_d([1, 2, 1, 2, "h", "h", "h"]))

        assert constraint.partial_func(3, _d([]))
        assert constraint.partial_func(6, _d([1, 2, "h", 1, 2]))
        assert constraint.partial_func(3, _d(["h", "h"]))
        assert not constraint.partial_func(9, _d([1, 2, 1, 2, "h", "h", "h"]))

    def test_has_exact_number_of_occurrences(self):
        constraint = O(L.state_count("h", exactly=2))
        assert not constraint(_d([]))
        assert not constraint(_d([1, 2, "h", 1, 2]))
        assert constraint(_d(["h", "h"]))
        assert not constraint(_d([1, 2, 1, 2, "h", "h", "h"]))

        assert not constraint.partial_func(1, _d([]))
        assert constraint.partial_func(10, _d([1, 2, "h", 1, 2]))
        assert constraint.partial_func(7, _d(["h", "h"]))
        assert not constraint.partial_func(8, _d([1, 2, 1, 2, "h", "h", "h"]))

    def test_appears_at_least_once(self):
        constraint = O(L.state_occurs("h"))
        assert not constraint(_d([]))
        assert constraint(_d([1, 2, "h", 1, 2]))
        assert constraint(_d(["h", "h"]))
        assert constraint(_d([1, 2, 1, 2, "h", "h", "h"]))

        # Should always be true
        assert constraint.partial_func(10, _d([]))
        assert constraint.partial_func(10, _d([1, 2, "h", 1, 2]))
        assert constraint.partial_func(10, _d(["h", "h"]))
        assert constraint.partial_func(10, _d([1, 2, 1, 2, "h", "h", "h"]))

    def test_does_not_occur(self):
        constraint = O(L.state_never_occurs("h"))
        assert constraint(_d([]))
        assert constraint(_d([1, 2, 1, 2]))
        assert not constraint(_d(["h", "h"]))
        assert not constraint(_d([1, 2, 1, 2, "h", "h", "h"]))

        assert constraint.partial_func(4, _d([]))
        assert constraint.partial_func(5, _d([1, 2, 1, 2]))
        assert not constraint.partial_func(6, _d(["h", "h"]))
        assert not constraint.partial_func(7, _d([1, 2, 1, 2, "h", "h", "h"]))

    def test_fix_final_state(self):
        constraint = O(L.final_state_is("h"))
        assert not constraint(_d([]))
        assert not constraint(_d([1, 2, "h", 1, 2]))
        assert constraint(_d(["h", "h"]))
        assert constraint(_d([1, 2, 1, 2, "h", "h", "h"]))

        # Always true
        assert constraint.partial_func(2, _d([]))
        assert constraint.partial_func(100, _d([1, 2, "h", 1, 2]))
        assert constraint.partial_func(3, _d(["h", "h"]))
        assert constraint.partial_func(8, _d([1, 2, 1, 2, "h", "h", "h"]))

    def test_occurs_only_in_time_frame(self):
        seq = _d([1, 2, 3, 4, 5, 5, 5])
        assert O(L.occurs_only_in_window(3, start=2, end=4))(seq)
        assert not O(L.occurs_only_in_window(2, start=2, end=4))(seq)
        assert O(L.occurs_only_in_window(6, start=0, end=5))(seq)
        assert O(L.occurs_only_in_window(7))(seq)  # 1 occurs before the range
        assert not O(L.occurs_only_in_window(5, end=6))(seq)  # 5 is at the end
        assert not O(L.occurs_only_in_window(1, start=1))(seq)  # 1 is at the start
        assert O(L.occurs_only_in_window(1))(
            _d([])
        )  # No occurrences in an empty sequence

        assert O(L.occurs_only_in_window(3, start=2, end=4)).partial_func(8, seq)
        assert not O(L.occurs_only_in_window(2, start=2, end=4)).partial_func(8, seq)
        assert O(L.occurs_only_in_window(6, start=2, end=100)).partial_func(8, seq)
        assert O(L.occurs_only_in_window(7)).partial_func(
            8, seq
        )  # 1 occurs before the range
        assert not O(L.occurs_only_in_window(5, end=6)).partial_func(
            8, seq
        )  # 5 is at the end
        assert not O(L.occurs_only_in_window(1, start=1)).partial_func(
            8, seq
        )  # 1 is at the start
        assert O(L.occurs_only_in_window(1)).partial_func(
            2, _d([])
        )  # No occurrences in an empty sequence

    def test_occurs_at_least_once_in_time_frame(self):
        seq = _d([1, 2, 3, 4, 5, 5, 5])
        assert O(L.occurs_in_window(3, start=2, end=4))(seq)
        assert not O(L.occurs_in_window(2, start=2, end=4))(seq)
        assert not O(L.occurs_in_window(6, start=0, end=5))(seq)
        assert not O(L.occurs_in_window(7))(seq)  # 1 occurs before the range
        assert O(L.occurs_in_window(5, end=6))(seq)  # 5 is at the end
        assert not O(L.occurs_in_window(1, start=1))(seq)  # 1 is at the start
        assert not O(L.occurs_in_window(1))(
            _d([])
        )  # No occurrences in an empty sequence

        assert O(L.occurs_in_window(3, start=2, end=4)).partial_func(8, seq)
        assert not O(L.occurs_in_window(2, start=2, end=4)).partial_func(8, seq)
        assert O(L.occurs_in_window(6, start=0, end=10)).partial_func(8, seq)
        # Without upper_t the window ends at T: a prefix shorter than T can
        # still get val (regression: these returned False), a full one
        # cannot.
        assert O(L.occurs_in_window(7)).partial_func(8, seq)
        assert not O(L.occurs_in_window(7)).partial_func(7, seq)
        assert O(L.occurs_in_window(5, end=6)).partial_func(8, seq)  # 5 is at the end
        assert O(L.occurs_in_window(1, start=1)).partial_func(8, seq)
        assert not O(L.occurs_in_window(1, start=1)).partial_func(
            7, seq
        )  # 1 is only at the start
        assert O(L.occurs_in_window(1)).partial_func(
            2, _d([])
        )  # An empty prefix can still be completed

    def test_or_constraints(self):
        constraint1 = O(L.state_count("h", at_least=3))
        constraint2 = O(L.state_count("h", at_most=1))
        constraint = O(L.any_of(lib(constraint1), lib(constraint2)))
        assert constraint(_d([]))
        assert constraint(_d([1, 2, "h", 1, 2]))
        assert not constraint(_d(["h", "h"]))
        assert constraint(_d([1, 2, 1, 2, "h", "h", "h"]))

        assert constraint.partial_func(2, _d([]))
        assert constraint.partial_func(17, _d([1, 2, "h", 1, 2]))
        assert constraint.partial_func(3, _d(["h", "h"]))
        assert not constraint.partial_func(2, _d(["h", "h"]))
        assert constraint.partial_func(8, _d([1, 2, 1, 2, "h", "h", "h"]))

    def test_not_constraint(self):
        constraint = O(L.state_count("h", exactly=2))
        constraint = O(L.negate(lib(constraint)))
        assert constraint(_d([]))
        assert constraint(_d([1, 2, "h", 1, 2]))
        assert not constraint(_d(["h", "h"]))
        assert constraint(_d([1, 2, 1, 2, "h", "h", "h"]))

        # Should all be true
        assert constraint.partial_func(10, _d([]))
        assert constraint.partial_func(10, _d([1, 2, "h", 1, 2]))
        assert constraint.partial_func(10, _d(["h", "h"]))
        assert constraint.partial_func(10, _d([1, 2, 1, 2, "h", "h", "h"]))

    def test_xor_constraints(self):
        constraint1 = O(L.state_count("h", at_least=2))
        constraint2 = O(L.state_count("h", at_most=2))
        constraint = O(L.exactly_one_of(lib(constraint1), lib(constraint2)))
        assert constraint(_d([]))
        assert constraint(_d([1, 2, "h", 1, 2]))
        assert not constraint(_d(["h", "h"]))
        assert constraint(_d([1, 2, 1, 2, "h", "h", "h"]))

        assert constraint.partial_func(5, _d([]))
        assert constraint.partial_func(7, _d([1, 2, "h", 1, 2]))
        assert constraint.partial_func(2, _d(["h", "h"]))
        assert constraint.partial_func(3, _d(["h", "h"]))
        assert constraint.partial_func(17, _d([1, 2, 1, 2, "h", "h", "h"]))

        constraint1 = O(L.state_count("h", at_least=3))
        constraint2 = O(L.state_count("h", at_most=1))
        constraint = O(L.exactly_one_of(lib(constraint1), lib(constraint2)))
        assert not constraint(_d(["h", "h"]))

        assert constraint.partial_func(3, _d(["h", "h"]))

        constraint1 = O(L.state_count("h", at_most=2))
        constraint2 = O(L.state_count("h", at_most=1))
        constraint = O(L.exactly_one_of(lib(constraint1), lib(constraint2)))
        assert not constraint.partial_func(10, _d(["h", "h", "h"]))

    def test_and_constraints(self):
        constraint1 = O(L.state_count("h", at_least=2))
        constraint2 = O(L.state_count("h", at_most=2))
        constraint = O(L.all_of(lib(constraint1), lib(constraint2)))
        assert not constraint(_d([]))
        assert not constraint(_d([1, 2, "h", 1, 2]))
        assert constraint(_d(["h", "h"]))
        assert not constraint(_d([1, 2, 1, 2, "h", "h", "h"]))

        assert not constraint.partial_func(1, _d([]))
        assert constraint.partial_func(2, _d([]))
        assert constraint.partial_func(9, _d([1, 2, "h", 1, 2]))
        assert constraint.partial_func(9, _d(["h", "h"]))
        assert not constraint.partial_func(9, _d([1, 2, 1, 2, "h", "h", "h"]))


# ---------------------------------------------------------------------
# Every family agrees with the automaton (``holds``) on every sequence
# ---------------------------------------------------------------------


HMM = three_state_hmm()
A, B, C = list(HMM.hidden_states)
CASES = [
    L.state_count(A, at_least=1, at_most=2),
    L.state_count(B, at_least=2),
    L.state_never_occurs(C),
    L.state_at_time(C, time_step=1),
    L.final_state_is(B),
    L.forbid_transition(from_state=A, to_state=B),
    L.occurs_only_in_window(C, start=1, end=3),
    L.occurs_in_window(A, start=2),
    L.never_occurs_after(C, after_first=A),
    L.never_occurs_after(A, after_first=C),
    L.occurs_before(A, before_first=C),
    L.occurs_after(A, after_first=C),
    L.no_repeated_states(),
    L.states_in_contiguous_blocks(),
    L.state_count(A, at_least=2) | L.final_state_is(C),
    ~L.state_count(B, at_least=2),
    L.exactly_one_of(L.state_occurs(A), L.state_at_time(C, time_step=0)),
    L.implies(condition=L.state_occurs(A), consequence=L.final_state_is(B)),
    ~(L.state_count(A, at_least=2) | L.state_never_occurs(C)),
]
SEQS = [xs for T in range(1, 5) for xs in itertools.product([A, B, C], repeat=T)]


def _mvr_accepts(mvr, xs):
    if isinstance(mvr, HomMVR):
        m = mvr.ini[xs[0]]
        for x in xs[1:]:
            m = mvr.upd[m, x]
        return mvr.evl[m]
    raise AssertionError("library constraints write homogeneous MVRs")


def _recursive_accepts(rec, xs):
    s = rec.initial(xs[0])
    for x in xs[1:]:
        s = rec.update(s, x)
    return rec.feasible(s)


@pytest.mark.parametrize("constraint", CASES, ids=lambda c: c.name)
def test_families_agree_with_the_automaton(constraint):
    for family in constraint.families:
        c = constraint.to(family)
        for xs in SEQS:
            expected = constraint.holds(xs)
            if family == "oracle":
                got = c(dict(enumerate(xs)))
                # A completable prefix is never pruned.
                for t in range(len(xs) + 1):
                    if expected:
                        assert c.partial_func(len(xs), dict(enumerate(xs[:t])))
            elif family == "factor_oracle":
                data = type("Data", (), {"T": list(range(len(xs)))})()
                nodes = c.nodes(data) if callable(c.nodes) else c.nodes
                got = c({n: xs[n[1]] for n in nodes}, data)
            elif family == "recursive":
                got = _recursive_accepts(c, xs)
            elif family == "mvr":
                got = _mvr_accepts(c(HMM), xs)
            else:
                continue  # smoek: solved against brute force in the examples
            assert got == expected, (family, xs)


def test_families():
    assert L.state_count(A, at_least=1, at_most=2).families == (
        "oracle",
        "factor_oracle",
        "recursive",
        "mvr",
        "smoek",
    )
    assert "mvr" not in L.state_at_time(A, time_step=0).families
    assert "mvr" in L.state_at_time(A, time_step=-1).families
    assert "smoek" not in L.no_repeated_states().families
    assert "smoek" in L.no_repeated_states(states=[A, B, C]).families
    assert "smoek" not in L.states_in_contiguous_blocks().families
    assert L.all_different(nodes=["X", "Y"], states=[0, 1]).families == (
        "factor_oracle",
        "smoek",
    )


def test_combinations_take_the_families_their_parts_share():
    for combination in [
        L.state_count(A, at_least=2) & L.state_never_occurs(B),
        L.state_count(A, at_least=2) | L.state_never_occurs(B),
        L.state_count(A, at_least=2) ^ L.state_never_occurs(B),
        ~L.state_count(A, at_least=1, at_most=2),
        ~L.never_occurs_after(A, after_first=B),
    ]:
        assert combination.families == (
            "oracle",
            "factor_oracle",
            "recursive",
            "mvr",
            "smoek",
        )
    assert "smoek" not in (L.state_occurs(A) | L.states_in_contiguous_blocks()).families


def test_negation_with_an_exact_negation_needs_no_disjunction():
    negated = (~L.state_count(A, at_least=2)).to("smoek")
    assert negated.logic is None
    assert negated.name == f"negate(state_count({A!r}, at_least=2))"
    assert (~L.never_occurs_after(A, after_first=B)).to("smoek").logic is not None


def test_negations():
    assert L.state_count(A, at_least=3).negation().bounds.ub == 2
    assert L.state_count(A, at_most=3).negation().bounds.lb == 4
    assert L.state_never_occurs(A).negation().bounds.lb == 1
    assert L.state_occurs(A).negation().bounds.ub == 0
    assert L.state_count(A, at_least=1, at_most=2).negation() is None
    assert L.never_occurs_after(A, after_first=B).negation() is None
    assert (~L.state_count(A, at_least=3)).negation().name == L.state_count(
        A, at_least=3
    ).name


def test_names_read_like_the_calls():
    assert L.state_count(A, at_least=1, at_most=2).name == (
        f"state_count({A!r}, at_least=1, at_most=2)"
    )
    assert L.state_count(A, exactly=2).name == f"state_count({A!r}, exactly=2)"
    assert L.state_count("Rainy", exactly=2, node="W").name == (
        "state_count('Rainy', exactly=2, node='W')"
    )
    assert L.occurs_in_window(A, start=1, end=3).name == (
        f"occurs_in_window({A!r}, start=1, end=3)"
    )
    assert L.never_occurs_after(A, after_first=B).name == (
        f"never_occurs_after({A!r}, after_first={B!r})"
    )
    assert (L.state_never_occurs(A) & L.state_never_occurs(B)).name == (
        f"all_of(state_never_occurs({A!r}), state_never_occurs({B!r}))"
    )
    assert (~L.state_count(A, at_least=2)).negation().name == (
        f"state_count({A!r}, at_least=2)"
    )
    assert L.state_count(A, at_least=1, name="mine").to("oracle").name == "mine"


def test_options_are_keyword_only():
    with pytest.raises(TypeError):
        L.state_count(A, 1, 2)
    with pytest.raises(TypeError):
        L.occurs_in_window(A, 1, 3)
    with pytest.raises(TypeError):
        L.forbid_transition(A, B)
    with pytest.raises(TypeError):
        L.implies(L.state_occurs(A), L.final_state_is(B))


def test_exactly_excludes_the_other_bounds():
    with pytest.raises(InvalidInputError, match="not both"):
        L.state_count(A, exactly=2, at_most=3)
    with pytest.raises(InvalidInputError, match="not both"):
        L.count_nodes_in_state({"X": 1}, exactly=1, at_least=0)


@pytest.mark.parametrize(
    "build,match",
    [
        (lambda: L.state_count(A), "at_least=, at_most= or exactly="),
        (lambda: L.state_count(A, at_least=-1, at_most=2), "must not be negative"),
        (lambda: L.state_count(A, at_least=3, at_most=2), "is above at_most"),
        (lambda: L.state_at_time(A, time_step=-2), "time_step must be 0 or more"),
        (lambda: L.all_different(nodes=["X"], states=[0, 1]), "at least two nodes"),
        (lambda: L.all_of(), "at least one constraint"),
        (
            lambda: L.all_of(L.state_never_occurs(A).to("oracle")),
            "combines library constraints",
        ),
        (
            lambda: L.state_count(A, at_least=1).to("pyomo"),
            "cannot be written in the 'pyomo'",
        ),
        (
            lambda: (L.state_occurs(A) | L.states_in_contiguous_blocks()).to("smoek"),
            "cannot be written",
        ),
    ],
)
def test_invalid_input(build, match):
    with pytest.raises(InvalidInputError, match=match):
        build()


def test_state_at_mvr_needs_the_last_step():
    # to() checks the families first, so this is the error users see.
    with pytest.raises(InvalidInputError, match="'mvr'"):
        L.state_at_time(A, time_step=0).to("mvr")


def test_library_constraints_are_immutable():
    constraint = L.state_count(A, at_least=1, at_most=2)
    with pytest.raises(AttributeError, match="immutable"):
        constraint.bounds = L.Bounds(5, None)
    with pytest.raises(AttributeError, match="immutable"):
        (L.state_never_occurs(A) | L.state_never_occurs(B)).op = "and"
    with pytest.raises(TypeError, match="read-only"):
        L.count_nodes_in_state({"X": 1}, at_most=1).targets["Y"] = 1
    assert isinstance(L.all_different(nodes=["X", "Y"], states=[0, 1]).nodes, tuple)

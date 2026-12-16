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
        assert O(L.distinct())(_d([1, 2]))
        assert not O(L.distinct())(_d([1, 1]))
        assert O(L.distinct())(_d([]))

        assert O(L.distinct()).partial_func(3, _d([1, 2]))
        assert not O(L.distinct()).partial_func(3, _d([1, 1]))
        assert O(L.distinct()).partial_func(0, _d([]))

    def test_always_appears_before(self):
        constraint = OL(L.always_before, 1, 2)
        assert OL(L.always_before, 1, 2)(_d([1, 2]))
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
        constraint = OL(L.once_before, 1, 2)
        assert OL(L.once_before, 1, 2)(_d([1, 2]))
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
        constraint = OL(L.always_after, 2, 1)
        assert OL(L.always_after, 2, 1)(_d([1, 2]))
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
        constraint = OL(L.once_after, 1, 2)
        assert not OL(L.once_after, 1, 2)(_d([1, 2]))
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
        constraint = O(L.contiguous())
        assert constraint(_d([]))
        assert constraint(_d([1, 1, 1, 2, 2, 2, 7, 7]))
        assert not constraint(_d([1, 2, 2, 7, 7, 7, 7, 1]))

        assert constraint.partial_func(2, _d([]))
        assert constraint.partial_func(10, _d([1, 1, 1, 2, 2, 2, 7, 7]))
        assert not constraint.partial_func(10, _d([1, 2, 2, 7, 7, 7, 7, 1]))

    def test_has_minimum_number_of_occurrences(self):
        constraint = OL(L.at_least, "h", 2)
        assert not constraint(_d([]))
        assert not constraint(_d([1, 2, "h", 1, 2]))
        assert constraint(_d(["h", "h"]))
        assert constraint(_d([1, 2, 1, 2, "h", "h", "h"]))

        assert not constraint.partial_func(1, _d([]))
        assert constraint.partial_func(10, _d([1, 2, "h", 1, 2]))
        assert constraint.partial_func(11, _d(["h", "h"]))
        assert constraint.partial_func(12, _d([1, 2, 1, 2, "h", "h", "h"]))

    def test_has_maximum_number_of_occurrences(self):
        constraint = OL(L.at_most, "h", 2)
        assert constraint(_d([]))
        assert constraint(_d([1, 2, "h", 1, 2]))
        assert constraint(_d(["h", "h"]))
        assert not constraint(_d([1, 2, 1, 2, "h", "h", "h"]))

        assert constraint.partial_func(3, _d([]))
        assert constraint.partial_func(6, _d([1, 2, "h", 1, 2]))
        assert constraint.partial_func(3, _d(["h", "h"]))
        assert not constraint.partial_func(9, _d([1, 2, 1, 2, "h", "h", "h"]))

    def test_has_exact_number_of_occurrences(self):
        constraint = OL(L.exactly, "h", 2)
        assert not constraint(_d([]))
        assert not constraint(_d([1, 2, "h", 1, 2]))
        assert constraint(_d(["h", "h"]))
        assert not constraint(_d([1, 2, 1, 2, "h", "h", "h"]))

        assert not constraint.partial_func(1, _d([]))
        assert constraint.partial_func(10, _d([1, 2, "h", 1, 2]))
        assert constraint.partial_func(7, _d(["h", "h"]))
        assert not constraint.partial_func(8, _d([1, 2, 1, 2, "h", "h", "h"]))

    def test_appears_at_least_once(self):
        constraint = OL(L.appears, "h")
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
        constraint = OL(L.never, "h")
        assert constraint(_d([]))
        assert constraint(_d([1, 2, 1, 2]))
        assert not constraint(_d(["h", "h"]))
        assert not constraint(_d([1, 2, 1, 2, "h", "h", "h"]))

        assert constraint.partial_func(4, _d([]))
        assert constraint.partial_func(5, _d([1, 2, 1, 2]))
        assert not constraint.partial_func(6, _d(["h", "h"]))
        assert not constraint.partial_func(7, _d([1, 2, 1, 2, "h", "h", "h"]))

    def test_fix_final_state(self):
        constraint = OL(L.final_state, "h")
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
        assert OL(L.only_in_window, 3, lower=2, upper=4)(seq)
        assert not OL(L.only_in_window, 2, lower=2, upper=4)(seq)
        assert OL(L.only_in_window, 6, lower=0, upper=5)(seq)
        assert OL(L.only_in_window, 7)(seq)  # 1 occurs before the range
        assert not OL(L.only_in_window, 5, upper=6)(seq)  # 5 is at the end
        assert not OL(L.only_in_window, 1, lower=1)(seq)  # 1 is at the start
        assert OL(L.only_in_window, 1)(_d([]))  # No occurrences in an empty sequence

        assert OL(L.only_in_window, 3, lower=2, upper=4).partial_func(8, seq)
        assert not OL(L.only_in_window, 2, lower=2, upper=4).partial_func(8, seq)
        assert OL(L.only_in_window, 6, lower=2, upper=100).partial_func(8, seq)
        assert OL(L.only_in_window, 7).partial_func(8, seq)  # 1 occurs before the range
        assert not OL(L.only_in_window, 5, upper=6).partial_func(
            8, seq
        )  # 5 is at the end
        assert not OL(L.only_in_window, 1, lower=1).partial_func(
            8, seq
        )  # 1 is at the start
        assert OL(L.only_in_window, 1).partial_func(
            2, _d([])
        )  # No occurrences in an empty sequence

    def test_occurs_at_least_once_in_time_frame(self):
        seq = _d([1, 2, 3, 4, 5, 5, 5])
        assert OL(L.in_window, 3, lower=2, upper=4)(seq)
        assert not OL(L.in_window, 2, lower=2, upper=4)(seq)
        assert not OL(L.in_window, 6, lower=0, upper=5)(seq)
        assert not OL(L.in_window, 7)(seq)  # 1 occurs before the range
        assert OL(L.in_window, 5, upper=6)(seq)  # 5 is at the end
        assert not OL(L.in_window, 1, lower=1)(seq)  # 1 is at the start
        assert not OL(L.in_window, 1)(_d([]))  # No occurrences in an empty sequence

        assert OL(L.in_window, 3, lower=2, upper=4).partial_func(8, seq)
        assert not OL(L.in_window, 2, lower=2, upper=4).partial_func(8, seq)
        assert OL(L.in_window, 6, lower=0, upper=10).partial_func(8, seq)
        # Without upper_t the window ends at T: a prefix shorter than T can
        # still get val (regression: these returned False), a full one
        # cannot.
        assert OL(L.in_window, 7).partial_func(8, seq)
        assert not OL(L.in_window, 7).partial_func(7, seq)
        assert OL(L.in_window, 5, upper=6).partial_func(8, seq)  # 5 is at the end
        assert OL(L.in_window, 1, lower=1).partial_func(8, seq)
        assert not OL(L.in_window, 1, lower=1).partial_func(
            7, seq
        )  # 1 is only at the start
        assert OL(L.in_window, 1).partial_func(
            2, _d([])
        )  # An empty prefix can still be completed

    def test_or_constraints(self):
        constraint1 = OL(L.at_least, "h", 3)
        constraint2 = OL(L.at_most, "h", 1)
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
        constraint = OL(L.exactly, "h", 2)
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
        constraint1 = OL(L.at_least, "h", 2)
        constraint2 = OL(L.at_most, "h", 2)
        constraint = O(L.one_of(lib(constraint1), lib(constraint2)))
        assert constraint(_d([]))
        assert constraint(_d([1, 2, "h", 1, 2]))
        assert not constraint(_d(["h", "h"]))
        assert constraint(_d([1, 2, 1, 2, "h", "h", "h"]))

        assert constraint.partial_func(5, _d([]))
        assert constraint.partial_func(7, _d([1, 2, "h", 1, 2]))
        assert constraint.partial_func(2, _d(["h", "h"]))
        assert constraint.partial_func(3, _d(["h", "h"]))
        assert constraint.partial_func(17, _d([1, 2, 1, 2, "h", "h", "h"]))

        constraint1 = OL(L.at_least, "h", 3)
        constraint2 = OL(L.at_most, "h", 1)
        constraint = O(L.one_of(lib(constraint1), lib(constraint2)))
        assert not constraint(_d(["h", "h"]))

        assert constraint.partial_func(3, _d(["h", "h"]))

        constraint1 = OL(L.at_most, "h", 2)
        constraint2 = OL(L.at_most, "h", 1)
        constraint = O(L.one_of(lib(constraint1), lib(constraint2)))
        assert not constraint.partial_func(10, _d(["h", "h", "h"]))

    def test_and_constraints(self):
        constraint1 = OL(L.at_least, "h", 2)
        constraint2 = OL(L.at_most, "h", 2)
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
    L.count(A, 1, 2),
    L.at_least(B, 2),
    L.never(C),
    L.state_at(C, 1),
    L.final_state(B),
    L.forbid_transition(A, B),
    L.only_in_window(C, 1, 3),
    L.in_window(A, 2),
    L.always_before(C, A),
    L.always_after(C, A),
    L.once_before(A, C),
    L.once_after(A, C),
    L.distinct(),
    L.contiguous(),
    L.at_least(A, 2) | L.final_state(C),
    ~L.at_least(B, 2),
    L.one_of(L.appears(A), L.state_at(C, 0)),
    L.implies(L.appears(A), L.final_state(B)),
    ~(L.at_least(A, 2) | L.never(C)),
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
    assert L.count(A, 1, 2).families == (
        "oracle",
        "factor_oracle",
        "recursive",
        "mvr",
        "smoek",
    )
    assert "mvr" not in L.state_at(A, 0).families
    assert "mvr" in L.state_at(A, -1).families
    assert "smoek" not in L.distinct().families
    assert "smoek" in L.distinct([A, B, C]).families
    assert "smoek" not in L.contiguous().families
    assert L.all_different(["X", "Y"], [0, 1]).families == ("factor_oracle", "smoek")


def test_smoek_families_of_combinations():
    assert "smoek" in (L.at_least(A, 2) & L.never(B)).families
    assert "smoek" not in (L.at_least(A, 2) | L.never(B)).families
    assert "smoek" not in (L.at_least(A, 2) ^ L.never(B)).families
    assert "smoek" in (~L.at_least(A, 2)).families
    assert "smoek" in (~L.at_most(A, 2)).families
    # not (1 <= n <= 2) is n == 0 or n >= 3: no single count.
    assert "smoek" not in (~L.count(A, 1, 2)).families
    assert "smoek" in (~(L.at_least(A, 2) | L.never(B))).families
    assert "smoek" not in (~L.always_before(A, B)).families


def test_negations():
    assert L.at_least(A, 3).negation().ub == 2
    assert L.at_most(A, 3).negation().lb == 4
    assert L.never(A).negation().lb == 1
    assert L.appears(A).negation().ub == 0
    assert L.count(A, 1, 2).negation() is None
    assert L.always_before(A, B).negation() is None
    assert (~L.at_least(A, 3)).negation().name == L.at_least(A, 3).name


def test_names():
    assert L.count(A, 1, 2).name == f"count(H={A!r},>=1,<=2)"
    assert L.exactly(A, 2).name == f"count(H={A!r},==2)"
    assert (L.never(A) & L.never(B)).name == f"and(never({A!r}),never({B!r}))"
    assert L.count(A, 1, name="mine").to("oracle").name == "mine"


@pytest.mark.parametrize(
    "build,match",
    [
        (lambda: L.count(A), "lower bound, an upper bound or both"),
        (lambda: L.count(A, -1, 2), "must not be negative"),
        (lambda: L.count(A, 3, 2), "is above the upper bound"),
        (lambda: L.state_at(A, -2), "a time step or -1"),
        (lambda: L.InWindow(A, mode="never"), "mode must be"),
        (lambda: L.Precedence(A, B, kind="later"), "kind must be one of"),
        (lambda: L.all_different(["X"], [0, 1]), "at least two nodes"),
        (lambda: L.all_of(), "at least one constraint"),
        (lambda: L.all_of(L.never(A).to("oracle")), "combines library constraints"),
        (lambda: L.count(A, 1).to("pyomo"), "cannot be written in the 'pyomo'"),
        (lambda: (L.never(A) | L.never(B)).to("smoek"), "cannot be written"),
    ],
)
def test_invalid_input(build, match):
    with pytest.raises(InvalidInputError, match=match):
        build()


def test_state_at_mvr_needs_the_last_step():
    # to() checks the families first, so this is the error users see.
    with pytest.raises(InvalidInputError, match="'mvr'"):
        L.state_at(A, 0).to("mvr")


def test_library_constraints_are_immutable():
    constraint = L.count(A, 1, 2)
    with pytest.raises(AttributeError, match="immutable"):
        constraint.lb = 5
    with pytest.raises(AttributeError, match="immutable"):
        (L.never(A) | L.never(B)).op = "and"
    with pytest.raises(TypeError, match="read-only"):
        L.count_nodes({"X": 1}, ub=1).targets["Y"] = 1
    assert isinstance(L.all_different(["X", "Y"], [0, 1]).nodes, tuple)

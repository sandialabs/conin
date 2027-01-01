"""A* with oracle constraints: the partial-feasibility pruning and the partial functions it relies on."""

import itertools

import pytest

import conin.examples.hidden_markov_model as tc
from conin.algorithms.map.full_map import fmap_query
from conin.algorithms.feasibility import is_feasible
from conin.constrained_models import ConstrainedGraphicalModel
from conin.constraints import OracleConstraint
from conin.constraints.library import occurs_in_window, occurs_only_in_window
from conin.exceptions import InvalidInputError
from conin.algorithms.map.full_map.oracle.a_star_hmm import a_star_
from conin.algorithms.scoring import log_probability
from conin.examples.tests.builders import in_family


def _brute_force(cmodel, observed, num_solutions=1):
    """The best feasible sequences by enumeration (log P(hidden, observed))."""
    hmm = cmodel.model
    scored = []
    for seq in itertools.product(hmm.hidden_states, repeat=len(observed)):
        seq = list(seq)
        if not is_feasible(cmodel, seq):
            continue
        p = (
            log_probability(hmm, seq, observed=observed)
            if _possible(hmm, observed, seq)
            else None
        )
        if p is not None:
            scored.append((p, seq))
    scored.sort(key=lambda x: -x[0])
    return scored[:num_solutions]


def _possible(hmm, observed, seq):
    probs = [
        hmm.start_probs[seq[0]],
        hmm.emission_probs[seq[0], observed[0]],
    ]
    for t in range(1, len(seq)):
        probs.append(hmm.transition_probs[seq[t - 1], seq[t]])
        probs.append(hmm.emission_probs[seq[t], observed[t]])
    return all(p > 0 for p in probs)


class CountingOracle:
    """Counts the calls of a predicate and of its partial function."""

    def __init__(self, func, partial_func):
        self.calls = []
        self.partial_calls = []

        def f(states):
            self.calls.append(dict(states))
            return func(states)

        def pf(T, states):
            self.partial_calls.append(dict(states))
            return partial_func(T, states)

        self.constraint = OracleConstraint(func=f, partial_func=pf)


def test_pruning_rejects_the_extended_prefix_not_its_parent():
    # Regression: a_star_ checked
    # partial_is_feasible(seq) on the parent instead of the extension newSeq,
    # and an `or isinstance(hmm, ...)` test on the numeric HMM made the
    # condition always true.
    # "no h0 at all": every extension by h0 must be cut at once.
    counter = CountingOracle(
        func=lambda states: "h0" not in states.values(),
        partial_func=lambda T, states: "h0" not in states.values(),
    )
    cmodel = ConstrainedGraphicalModel(tc.sticky_hmm(), counter.constraint)
    observed = ["o0"] * 6
    results = fmap_query(cmodel, method="a_star", evidence=observed)
    assert results.termination_condition == "optimal"
    assert results.solution.states == ["h1"] * 6

    # The extensions are checked (prefixes of length 1..T), not the parents.
    assert {len(s) for s in counter.partial_calls} == set(range(1, 7))
    # Only the all-h1 path is ever expanded, so only it reaches the leaf check.
    assert counter.calls == [{t: "h1" for t in range(6)}]


def test_pruning_reduces_the_search_without_changing_the_optimum():
    cmodel = in_family(tc.sticky_h0_count_hmm(), "oracle")
    observed = ["o0"] * 20
    expected = ["h1"] * 8 + ["h0"] * 12
    # Without the pruning (it used to never fire) this search needs 983
    # iterations; with it, 506.
    assert (
        fmap_query(
            cmodel, method="a_star", evidence=observed, max_iterations=506
        ).solution.states
        == expected
    )
    # One iteration fewer finds no solution.
    results = fmap_query(cmodel, method="a_star", evidence=observed, max_iterations=505)
    assert results.solution is None and results.solutions == ()


# ---------------------------------------------------------------------
# Regression: a_star raised IndexError when it found no solution
# (it read output[0], or popped an empty heap)
# ---------------------------------------------------------------------


def test_no_solution_within_max_iterations_is_reported():
    # termination_condition says why the search stopped (it was overwritten
    # with "infeasible").
    cmodel = in_family(tc.sticky_h0_count_hmm(), "oracle")
    results = fmap_query(
        cmodel, method="a_star", evidence=["o0"] * 20, max_iterations=505
    )
    assert results.solution is None
    assert results.solutions == ()
    assert results.termination_condition == "max_iterations"
    assert results.status == "aborted"
    assert "Found 0 of the 1 solutions" in results.termination_message
    assert "max_iterations=505" in results.termination_message
    assert results.solve_time >= 0


def test_max_time_stops_the_search():
    cmodel = in_family(tc.sticky_h0_count_hmm(), "oracle")
    results = fmap_query(cmodel, method="a_star", evidence=["o0"] * 20, max_time=0)
    assert results.solution is None
    assert results.termination_condition == "max_time"
    assert results.status == "aborted"


def test_max_prefixes_stops_the_search():
    cmodel = in_family(tc.sticky_h0_count_hmm(), "oracle")
    results = fmap_query(cmodel, method="a_star", evidence=["o0"] * 20, max_prefixes=50)
    assert results.solution is None
    assert results.termination_condition == "max_prefixes"


def test_max_prefixes_through_fmap_query():
    from conin.algorithms.map.full_map import fmap_query

    cmodel = in_family(tc.sticky_h0_count_hmm(), "oracle")
    results = fmap_query(cmodel, method="a_star", evidence=["o0"] * 20, max_prefixes=50)
    assert results.termination_condition == "max_prefixes"


def test_a_partial_check_prunes_without_changing_the_result():
    from conin import oracle_constraint_fn

    hmm = in_family(tc.sticky_h0_count_hmm(), "oracle").model
    calls = []

    def at_most_two_h1(states):
        return list(states.values()).count("h1") <= 2

    @oracle_constraint_fn(
        partial=lambda T, states: calls.append(T) is None and at_most_two_h1(states)
    )
    def pruned(states):
        return at_most_two_h1(states)

    plain = oracle_constraint_fn()(at_most_two_h1)
    observed = ["o1"] * 8
    expected = fmap_query(
        ConstrainedGraphicalModel(hmm, plain), method="a_star", evidence=observed
    )
    results = fmap_query(
        ConstrainedGraphicalModel(hmm, pruned), method="a_star", evidence=observed
    )
    assert results.solutions == expected.solutions
    assert calls and set(calls) == {8}


def test_limits_that_are_not_reached_do_not_change_the_result():
    cmodel = in_family(tc.sticky_h0_count_hmm(), "oracle")
    observed = ["o0"] * 12
    expected = fmap_query(cmodel, method="a_star", evidence=observed)
    results = fmap_query(
        cmodel,
        method="a_star",
        evidence=observed,
        max_iterations=10**6,
        max_time=10**6,
        max_prefixes=10**6,
    )
    assert results.solutions == expected.solutions
    assert results.termination_condition == "optimal"


def test_progress_prints_the_search_state(capsys):
    cmodel = in_family(tc.sticky_h0_count_hmm(), "oracle")
    fmap_query(
        cmodel, method="a_star", evidence=["o0"] * 20, max_iterations=250, progress=True
    )
    out = capsys.readouterr().out
    assert "] Iteration 100: " in out and "] Iteration 200: " in out
    assert "] Searched: 250 iterations, " in out


def test_infeasible_model_is_reported():
    # At least 10 "h0" states cannot fit in 5 time steps: the heap empties.
    cmodel = in_family(tc.sticky_h0_count_hmm(), "oracle")
    results = fmap_query(cmodel, method="a_star", evidence=["o0"] * 5)
    assert results.solution is None
    assert results.solutions == ()
    assert results.termination_condition == "infeasible_or_zero_probability"


@pytest.mark.parametrize("num_solutions", [1, 3])
def test_no_solution_is_an_error_for_any_num_solutions(num_solutions):
    # It was "ok" for num_solutions > 1 (recursive A* said "error" when its
    # first step was already infeasible, and "ok" otherwise).
    cmodel = in_family(tc.sticky_h0_count_hmm(), "oracle")
    results = fmap_query(
        cmodel, method="a_star", evidence=["o0"] * 5, num_solutions=num_solutions
    )
    assert results.solutions == ()
    assert results.termination_condition == "infeasible_or_zero_probability"


def test_fewer_solutions_than_asked_for_are_returned():
    hmm = tc.sticky_hmm()
    never_h1 = OracleConstraint(func=lambda states: "h1" not in states.values())
    cmodel = ConstrainedGraphicalModel(hmm, never_h1)
    results = fmap_query(cmodel, method="a_star", evidence=["o0"] * 3, num_solutions=3)
    assert [s.states for s in results.solutions] == [["h0"] * 3]
    assert results.solution == results.solutions[0]
    assert results.termination_condition == "insufficient_solutions"
    assert results.status == "warning"
    assert results.termination_message.startswith(
        "Asked for 3 solutions, but only 1 exist"
    )


def test_fmap_query_a_star_without_a_solution():
    from conin.algorithms.map.full_map import fmap_query

    results = fmap_query(
        in_family(tc.sticky_h0_count_hmm(), "oracle"),
        method="a_star",
        evidence=["o0"] * 5,
    )
    assert results.solution is None and results.solutions == ()
    assert results.termination_condition == "infeasible_or_zero_probability"


@pytest.mark.parametrize("T", [11, 12, 13, 14])
@pytest.mark.parametrize("num_solutions", [1, 3])
def test_sticky_h0_count_hmm_oracle_matches_brute_force(T, num_solutions):
    cmodel = in_family(tc.sticky_h0_count_hmm(), "oracle")
    observed = (["o1", "o0", "o1"] * 5)[:T]
    results = fmap_query(
        cmodel, method="a_star", evidence=observed, num_solutions=num_solutions
    )
    expected = _brute_force(cmodel, observed, num_solutions)
    assert [s.states for s in results.solutions] == [seq for _, seq in expected]
    for sol, (p, _) in zip(results.solutions, expected):
        assert sol.log_potential == pytest.approx(p)


@pytest.mark.parametrize(
    "constraint",
    [
        occurs_only_in_window("h0", start=2).to("oracle"),
        occurs_only_in_window("h0", start=1, end=3).to("oracle"),
        occurs_in_window("h1", start=3).to("oracle"),
        occurs_in_window("h0", start=1, end=3).to("oracle"),
    ],
    ids=[
        "only_lower",
        "only_lower_upper",
        "at_least_once_lower",
        "at_least_once_window",
    ],
)
def test_time_frame_constraints_match_brute_force(constraint):
    # Regression: with no upper bound, the partial functions of
    # these two library constraints rejected completable prefixes (a prefix
    # ending in val, resp. a prefix without val yet), so the fixed pruning
    # would cut the optimum.
    cmodel = ConstrainedGraphicalModel(tc.sticky_hmm(), constraint)
    observed = ["o0", "o1", "o0", "o0", "o1", "o0"]
    results = fmap_query(cmodel, method="a_star", evidence=observed, num_solutions=2)
    expected = _brute_force(cmodel, observed, 2)
    assert [s.states for s in results.solutions] == [seq for _, seq in expected]


def test_time_frame_partial_functions_accept_completable_prefixes():
    only = occurs_only_in_window("a", start=2).to("oracle")
    # The window [2, T) has no upper bound, so "a" may be at any step >= 2.
    assert only.partial_func(4, {0: "b", 1: "b", 2: "a"})
    assert not only.partial_func(4, {0: "a"})
    assert only.partial_func(4, {0: "b", 1: "b", 2: "b", 3: "a"})
    # ... but not after the window's upper bound.
    assert (
        not occurs_only_in_window("a", start=1, end=3)
        .to("oracle")
        .partial_func(4, {0: "b", 1: "b", 2: "b", 3: "a"})
    )

    at_least = occurs_in_window("a", start=1).to("oracle")
    assert at_least.partial_func(3, {0: "b", 1: "b"})
    assert not at_least.partial_func(3, {0: "b", 1: "b", 2: "b"})
    assert at_least.partial_func(3, {0: "b", 1: "b", 2: "a"})


def test_a_star_bare_and_empty_constrained_models_agree():
    observed = ["o0", "o1", "o0", "o0"]
    bare = fmap_query(
        tc.sticky_hmm(), method="a_star", evidence=observed, num_solutions=3
    )
    empty = fmap_query(
        ConstrainedGraphicalModel(tc.sticky_hmm()),
        method="a_star",
        evidence=observed,
        num_solutions=3,
    )
    assert [s.states for s in bare.solutions] == [s.states for s in empty.solutions]


def test_a_star_rejects_families_without_a_search_representation():
    # fmap_query(method="a_star") runs the oracle or the recursive search;
    # other families have neither.
    with pytest.raises(InvalidInputError):
        fmap_query(
            tc.sticky_h0_count_hmm(family="pyomo"), method="a_star", evidence=["o0"] * 3
        )


def test_a_star_internal_needs_oracle_or_hmm():
    with pytest.raises(TypeError, match="needs oracle or hmm"):
        a_star_(observed=[0, 1])

import pytest

from conin.algorithms.inference.hmm_results import (
    hidden_states_from_unrolled,
    key_solutions_by_time,
)
from conin.algorithms.inference.results import MapSolution, map_results
from conin.algorithms.inference.query import _observed_time_range
from conin.algorithms.inference.query_checks import reject_partial_query
from conin.exceptions import InvalidInputError
from conin.representations.unrolled import unrolled_evidence


def test_key_solutions_by_time():
    solns = [MapSolution(states=["a", "b"]), MapSolution(states=["b", "b"])]
    original = map_results(solns, solvetime=0.0)
    results = key_solutions_by_time(original)
    assert original.solution.states == ["a", "b"]  # a copy, not changed in place
    assert results.solution.states == {0: "a", 1: "b"}
    assert not hasattr(results.solution, "hidden")
    assert results.solutions[1].states == {0: "b", 1: "b"}


@pytest.mark.parametrize(
    "keyed_by_time,expected", [(False, ["b", "c"]), (True, {1: "b", 2: "c"})]
)
def test_hidden_states_from_unrolled(keyed_by_time, expected):
    # Every solution is converted (the or_topas solutions used to keep the
    # unrolled keys: only results.solution was converted).
    states = {("H", 0): "a", ("H", 1): "b", ("H", 2): "c", ("E", 1): "x"}
    solns = [MapSolution(states=dict(states)), MapSolution(states=dict(states))]
    results = hidden_states_from_unrolled(
        map_results(solns, solvetime=0.0),
        start=1,
        stop=2,
        keyed_by_time=keyed_by_time,
    )
    assert results.solution.states == expected
    assert results.solutions[1].states == expected


@pytest.mark.parametrize("variables", [None, [], ["A", "B"], ("B", "A")])
def test_reject_partial_query_accepts_a_full_query(variables):
    reject_partial_query(variables, ("A", "B"))


def test_reject_partial_query_raises():
    with pytest.raises(NotImplementedError, match="method='variable_elimination'"):
        reject_partial_query(["A"], ("A", "B"))
    # Naming a node the model doesn't have is a partial query too.
    with pytest.raises(NotImplementedError, match="Partial MAP queries"):
        reject_partial_query(["A", "C"], ("A", "B"))


def test_observed_time_range():
    observed = ["a", "b", "c"]
    assert _observed_time_range(observed, 0, None) == (0, 2)
    assert _observed_time_range(observed, 0, 1) == (0, 1)
    assert _observed_time_range(observed, 1, 2) == (1, 2)
    with pytest.raises(InvalidInputError, match="stop=3 is past the last"):
        _observed_time_range(observed, 0, 3)


def test_unrolled_evidence():
    assert unrolled_evidence(["a", "b", "c"], 1, 2) == {("E", 1): "b", ("E", 2): "c"}

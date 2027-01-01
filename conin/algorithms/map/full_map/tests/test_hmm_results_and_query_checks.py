import pytest

from conin.algorithms.map.full_map.hmm_results import (
    hidden_states_from_unrolled,
    key_solutions_by_time,
)
from conin.algorithms.map.results import RawMapResults, RawSolution
from conin.algorithms.map.full_map.query import _observed_time_range
from conin.algorithms.map.full_map.query_checks import reject_partial_query
from conin.exceptions import InvalidInputError
from conin.representations.unrolled import unrolled_evidence


def test_key_solutions_by_time():
    solns = [RawSolution(states=["a", "b"]), RawSolution(states=["b", "b"])]
    raw = RawMapResults(solutions=solns)
    assert key_solutions_by_time(raw) is raw  # changed in place
    assert raw.solutions[0].states == {0: "a", 1: "b"}
    assert raw.solutions[1].states == {0: "b", 1: "b"}


@pytest.mark.parametrize(
    "keyed_by_time,expected", [(False, ["b", "c"]), (True, {1: "b", 2: "c"})]
)
def test_hidden_states_from_unrolled(keyed_by_time, expected):
    # Every solution is converted (the or_topas solutions used to keep the
    # unrolled keys: only results.solution was converted).
    states = {("H", 0): "a", ("H", 1): "b", ("H", 2): "c", ("E", 1): "x"}
    solns = [RawSolution(states=dict(states)), RawSolution(states=dict(states))]
    raw = hidden_states_from_unrolled(
        RawMapResults(solutions=solns),
        start=1,
        stop=2,
        keyed_by_time=keyed_by_time,
    )
    assert [s.states for s in raw.solutions] == [expected, expected]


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

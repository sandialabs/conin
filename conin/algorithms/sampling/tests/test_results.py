"""Tests for :mod:`conin.algorithms.sampling.results`."""

import dataclasses

import pytest

from conin.algorithms.results import TerminationCondition
from conin.algorithms.sampling.results import (
    SAMPLE_TERMINATION_CONDITIONS,
    Sample,
    SampleResults,
)


def _samples(n):
    return [Sample(states=[i]) for i in range(n)]


def test_completed_results():
    r = SampleResults(
        samples=_samples(2), termination_condition="completed", num_requested=2
    )
    assert r.status == "ok"
    assert r.samples == tuple(_samples(2))
    assert r.states == [[0], [1]]
    assert r.termination_message == "The samples asked for were drawn."
    assert r.to_dict()["samples"][0] == {
        "states": [0],
        "observed": None,
        "augmented": None,
    }


@pytest.mark.parametrize(
    "tc, n, requested, match",
    [
        ("completed", 1, 2, "need the 2 samples"),
        ("infeasible", 1, 1, "cannot have samples"),
        ("max_iterations", 2, 2, "fewer than the 2"),
        ("optimal", 1, 1, "cannot have termination condition"),
        ("converged", 1, 1, "cannot have termination condition"),
    ],
)
def test_inconsistent_results_raise(tc, n, requested, match):
    with pytest.raises(ValueError, match=match):
        SampleResults(
            samples=_samples(n), termination_condition=tc, num_requested=requested
        )


def test_samples_must_be_sample_objects():
    with pytest.raises(TypeError, match="Sample objects"):
        SampleResults(samples=[[0]], termination_condition="completed")


def test_aborted_and_infeasible_status():
    aborted = SampleResults(
        samples=_samples(1), termination_condition="max_iterations", num_requested=3
    )
    assert aborted.status == "aborted"
    infeasible = SampleResults(termination_condition="infeasible", num_requested=3)
    assert infeasible.status == "ok"


def test_samples_are_read_only():
    s = Sample(states=["a"], observed=["x"])
    with pytest.raises(dataclasses.FrozenInstanceError):
        s.states = []
    with pytest.raises(TypeError):
        s.states.append("b")
    assert s.states == ["a"]


def test_conditions():
    assert SAMPLE_TERMINATION_CONDITIONS == {
        TerminationCondition.completed,
        TerminationCondition.max_iterations,
        TerminationCondition.infeasible,
    }

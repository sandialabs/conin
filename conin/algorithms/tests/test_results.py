"""The shared base of the results (conin.algorithms.results)."""

import dataclasses
from typing import ClassVar

import munch
import pytest

from conin.algorithms.results import (
    DEFAULT_MESSAGES,
    STATUS_OF,
    AlgorithmResults,
    SolverStatus,
    TerminationCondition,
)


def test_every_condition_has_a_status_and_a_message():
    assert set(STATUS_OF) == set(TerminationCondition)
    assert set(DEFAULT_MESSAGES) == set(TerminationCondition)
    assert set(STATUS_OF.values()) == set(SolverStatus)


def test_status_message_and_condition_are_checked():
    results = AlgorithmResults(termination_condition="max_iterations", solvetime=1.0)
    assert results.termination_condition is TerminationCondition.max_iterations
    assert results.status is SolverStatus.aborted
    assert (
        results.termination_message == DEFAULT_MESSAGES[results.termination_condition]
    )
    assert isinstance(results.extra, munch.Munch)
    with pytest.raises(ValueError, match="'max_iterations: 10' is not a"):
        AlgorithmResults(termination_condition="max_iterations: 10")
    with pytest.raises(TypeError):
        AlgorithmResults()  # the termination condition is required


def test_a_subclass_limits_its_conditions():
    @dataclasses.dataclass(frozen=True, kw_only=True)
    class Fit(AlgorithmResults):
        TERMINATION_CONDITIONS: ClassVar = frozenset(
            {TerminationCondition.converged, TerminationCondition.max_iterations}
        )
        value: float

    assert Fit(termination_condition="converged", value=1.0).status == "ok"
    with pytest.raises(
        ValueError, match="Fit cannot have termination condition 'optimal'"
    ):
        Fit(termination_condition="optimal", value=1.0)
    fit = Fit(termination_condition="converged", value=1.0)
    assert fit.replace(value=2.0).value == 2.0
    with pytest.raises(ValueError, match="cannot have"):
        fit.replace(termination_condition="infeasible")
    assert fit.to_dict() == dict(
        status="ok",
        termination_condition="converged",
        termination_message=DEFAULT_MESSAGES[TerminationCondition.converged],
        solvetime=None,
        value=1.0,
    )


def test_replace_gives_the_copy_its_own_extra():
    results = AlgorithmResults(termination_condition="converged")
    results.extra.note = "original"
    copy = results.replace(solvetime=1.0)
    copy.extra.note = "copy"
    assert results.extra.note == "original" and copy.extra.note == "copy"

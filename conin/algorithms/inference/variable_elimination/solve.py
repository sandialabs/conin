"""Run a variable elimination MAP query and package the result."""

import math
from collections.abc import Callable, Collection, Mapping
from typing import Any, TypeVar

import munch

from pyomo.common.timing import TicTocTimer

from conin.algorithms.inference.results import (
    MapQueryResults,
    RawMapResults,
    RawSolution,
    TerminationCondition,
    finish,
)
from conin.algorithms.util.variable_elimination import max_product
from conin.io import save_model
from conin.graphical_models import DiscreteMarkovNetwork
from conin.representations.methods import reject_unexpected_options
from conin.representations.variable_elimination import (
    VariableEliminationRepresentation,
)

R = TypeVar("R")


def solve_variable_elimination_map_query_model(
    model: DiscreteMarkovNetwork,
    *,
    variables: Collection[Any] | None = None,
    evidence: Mapping[Any, Any] | None = None,
) -> MapQueryResults:
    """MAP query on a Markov network with variable elimination.

    Parameters
    ----------
    model : DiscreteMarkovNetwork
        E.g. ``cmodel.representation("variable_elimination").ve_model``.
    variables : list, optional
        The query variables (default: every node not in ``evidence``).  The
        other nodes that are not evidence are summed out (a partial MAP
        query).
    evidence : dict, optional
        ``{node: state}``.

    Returns
    -------
    MapQueryResults
        ``solution`` (``states``, a dict; ``log_potential`` and
        ``solver_objective`` are ``None``), ``solutions`` (``(solution,)``),
        ``status``, ``termination_condition``, ``termination_message`` and
        ``solve_time``; see
        :mod:`conin.algorithms.inference.results`.  If the evidence (with the
        constraint factors) has probability zero, there is no solution
        (``infeasible_or_zero_probability``: constraint factors are zeros too).

    Raises
    ------
    InvalidInputError
        For an unknown variable or state, or a variable that is also
        evidence.
    """
    return finish(_max_product(model, variables=variables, evidence=evidence))


def _max_product(
    model: DiscreteMarkovNetwork,
    *,
    variables: Collection[Any] | None,
    evidence: Mapping[Any, Any] | None,
) -> RawMapResults:
    """:func:`solve_variable_elimination_map_query_model`, unfinished."""
    solver_timer = TicTocTimer()
    solver_timer.tic(None)
    value, states = max_product(
        model.factors, model.states, variables=variables, evidence=evidence
    )
    solve_time = solver_timer.toc(None)
    if value == -math.inf:
        return RawMapResults.none(
            solve_time,
            TerminationCondition.infeasible_or_zero_probability,
            "Every assignment consistent with the evidence has probability zero "
            "(a zero of a factor, or a constraint factor that excludes it).",
        )
    return RawMapResults(solutions=[RawSolution(states=states)], solve_time=solve_time)


def _with_timing(timing: bool, func: Callable[[], R]) -> R:
    """Call ``func()``, printing START/STOP timer lines if ``timing``."""
    if timing:
        timer = TicTocTimer()
        timer.tic("map_query - START")

    result = func()

    if timing:
        timer.toc("map_query - STOP")

    return result


def _solve_variable_elimination(
    repn: VariableEliminationRepresentation, q: munch.Munch
) -> RawMapResults:
    """Solve a MAP query on a ``"variable_elimination"`` representation of an MN, BN or DBN.

    ``q`` is the query of :func:`~conin.algorithms.inference.map_query` (``variables``,
    ``evidence``, ``timing`` and ``options``).  The options are
    ``write_uai_file`` (save the factor model, with the constraint factors,
    to this file) and ``solution_with_evidence`` (add the evidence to
    ``solution.states``, as for the integer program and toulbar2).  Other options raise ``TypeError``.  An HMM is
    solved as its unrolled DBN
    (:func:`~conin.algorithms.inference.hmm_results.solve_unrolled_hmm`).
    """
    options = dict(q.options)
    write_uai_file = options.pop("write_uai_file", None)
    solution_with_evidence = options.pop("solution_with_evidence", False)
    reject_unexpected_options(options, "map_query(method='variable_elimination')")

    def _execute() -> RawMapResults:
        if write_uai_file:
            save_model(repn.ve_model, write_uai_file)
        raw = _max_product(repn.ve_model, variables=q.variables, evidence=q.evidence)
        if solution_with_evidence and q.evidence:
            raw.map_states(lambda s: {**s.states, **q.evidence})
        return raw

    return _with_timing(q.timing, _execute)

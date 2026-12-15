"""The shape of MAP query results.

Every MAP query (:func:`~conin.algorithms.inference.map_query` and the search and solve
functions it dispatches to) returns a ``Munch`` with

``solution``
    The best solution, the first of ``solutions`` (``None`` if none was
    found).
``solutions``
    The solutions found, best first.
``status``
    A :class:`SolverStatus`: whether the answer can be trusted.  ``"ok"``
    (the solutions asked for, or a proof that there are none),
    ``"warning"`` (fewer solutions than asked for), ``"aborted"`` (a limit
    stopped the search) or ``"error"`` (the solver failed).  It follows
    from the termination condition (:data:`STATUS_OF`).
``termination_condition``
    A :class:`TerminationCondition`: why the query stopped.  ``"optimal"``
    if the solutions asked for were found.  If the query has no solution
    (the evidence or the constraints exclude every assignment, or leave only
    assignments of probability zero), ``solution`` is ``None``,
    ``solutions`` is empty and the condition is one of :data:`NO_SOLUTION`:
    ``"infeasible"``, ``"zero_probability"``, or
    ``"infeasible_or_zero_probability"`` for the methods that cannot tell
    the two apart (:func:`has_no_solution` tests for all three).
    Both enums are string enums, so they compare equal to their strings.
``termination_message``
    A sentence about the termination condition for a person: for example
    how many solutions were asked for and found, or the solver's error.
``solvetime``
    The time spent in the solver or the search, in seconds.

Some methods add a diagnostic key (``cut_stats`` for the integer program with
cut generation).  Each solution has

``states``
    The MAP assignment: ``{node: state}``, or for an HMM the hidden states (a
    list, or a dict keyed by time step if the observations were a dict).
``log_potential``
    The score of the assignment together with the evidence:
    :func:`conin.algorithms.scoring.log_potential` of the model without its constraints.
    For a Bayesian network, DBN or HMM it is ``log P(x, e)`` (for an HMM,
    ``log P(hidden, observed)``), for a Markov network the sum of the log
    factors, ``log P(x, e) + log Z``.  It is not renormalised by the
    probability of the constraints, so it is comparable across methods.
    ``None`` for a partial MAP query, and from the functions that solve a
    backend model directly (``solve_*_map_query_model``), which do not see
    the model.  It is never ``-inf``: the scoring drops a solution of
    probability zero (toulbar2 encodes a zero probability as a large finite
    cost, so it can return one).
``solver_objective``
    The optimal objective value of the integer program or the toulbar2 cost
    function network, in the backend's own scale (not comparable across
    methods); ``None`` for the other methods.

The network-flow integer program adds ``variables`` (the nonzero model
variables) to each solution, and the MVR Viterbi adds ``augmented`` (the
decoded augmented path).
"""

import math
from enum import StrEnum
from collections.abc import Iterable, Mapping, Sequence
from typing import Any

import munch

from conin.graphical_models import HiddenMarkovModel
from conin.graphical_models.assignments import as_sequence
from conin.algorithms.scoring.assignment import hmm_path_log_potential, log_potential


class SolverStatus(StrEnum):
    """Whether a MAP query gave an answer that can be trusted."""

    ok = "ok"
    """A definitive answer: the best solutions, or a proof that there are none."""
    warning = "warning"
    """An answer, but weaker than asked for (fewer solutions than requested)."""
    aborted = "aborted"
    """A limit stopped the search; the solutions may be suboptimal or missing."""
    error = "error"
    """The solver failed; there is no answer."""


class TerminationCondition(StrEnum):
    """Why a MAP query stopped (see :data:`STATUS_OF`)."""

    optimal = "optimal"
    """The solutions asked for (the best ``num_solutions``) were found."""
    infeasible = "infeasible"
    """The evidence and the constraints exclude every assignment."""
    zero_probability = "zero_probability"
    """Some assignments are allowed, but all of them have probability zero."""
    infeasible_or_zero_probability = "infeasible_or_zero_probability"
    """No solution, and the method cannot tell ``infeasible`` from
    ``zero_probability`` (it treats zeros of the model as constraints)."""
    insufficient_solutions = "insufficient_solutions"
    """Fewer solutions than asked for, but at least one."""
    max_iterations = "max_iterations"
    """A search or solver stopped at its iteration limit."""
    max_time = "max_time"
    """A search or solver stopped at its time limit."""
    max_prefixes = "max_prefixes"
    """A* stopped at ``max_prefixes`` open prefixes."""
    solver_error = "solver_error"
    """The solver failed (``termination_message`` has its error)."""
    unknown = "unknown"
    """The solver stopped for a reason CONIN does not know."""


_TC = TerminationCondition

STATUS_OF: dict[TerminationCondition, SolverStatus] = {
    _TC.optimal: SolverStatus.ok,
    _TC.infeasible: SolverStatus.ok,
    _TC.zero_probability: SolverStatus.ok,
    _TC.infeasible_or_zero_probability: SolverStatus.ok,
    _TC.insufficient_solutions: SolverStatus.warning,
    _TC.max_iterations: SolverStatus.aborted,
    _TC.max_time: SolverStatus.aborted,
    _TC.max_prefixes: SolverStatus.aborted,
    _TC.solver_error: SolverStatus.error,
    _TC.unknown: SolverStatus.error,
}
"""The ``status`` of each ``termination_condition``."""

NO_SOLUTION: frozenset[TerminationCondition] = frozenset(
    {_TC.infeasible, _TC.zero_probability, _TC.infeasible_or_zero_probability}
)
"""The termination conditions that prove the query has no solution."""

DEFAULT_MESSAGES: dict[TerminationCondition, str] = {
    _TC.optimal: "The solutions asked for were found.",
    _TC.infeasible: "The evidence or the constraints exclude every assignment.",
    _TC.zero_probability: "Every assignment allowed has probability zero.",
    _TC.infeasible_or_zero_probability: (
        "No assignment is allowed: the evidence or the constraints exclude "
        "every assignment, or the allowed ones have probability zero."
    ),
    _TC.insufficient_solutions: "Fewer solutions were found than asked for.",
    _TC.max_iterations: "The search stopped at max_iterations.",
    _TC.max_time: "The search stopped at max_time.",
    _TC.max_prefixes: "The search stopped at max_prefixes.",
    _TC.solver_error: "The solver failed.",
    _TC.unknown: "The solver stopped for an unknown reason.",
}
"""The ``termination_message`` used when the method gives none."""


def map_solution(
    states: Any, *, solver_objective: float | None = None, **extra: Any
) -> munch.Munch:
    """One solution of a MAP query (``log_potential`` is set by the scoring)."""
    return munch.Munch(
        states=states, log_potential=None, solver_objective=solver_objective, **extra
    )


def map_results(
    solutions: Iterable[munch.Munch],
    *,
    solvetime: float,
    termination_condition: TerminationCondition = TerminationCondition.optimal,
    termination_message: str | None = None,
    **extra: Any,
) -> munch.Munch:
    """The result of a MAP query; ``solution`` is the first of ``solutions``.

    ``status`` is :data:`STATUS_OF` of the termination condition, and
    ``termination_message`` defaults to its :data:`DEFAULT_MESSAGES` entry.
    """
    termination_condition = TerminationCondition(termination_condition)
    solutions = list(solutions)
    return munch.Munch(
        solution=solutions[0] if solutions else None,
        solutions=solutions,
        status=STATUS_OF[termination_condition],
        termination_condition=termination_condition,
        termination_message=termination_message
        or DEFAULT_MESSAGES[termination_condition],
        solvetime=solvetime,
        **extra,
    )


def no_solution_results(
    solvetime: float,
    termination_condition: TerminationCondition = (
        TerminationCondition.infeasible_or_zero_probability
    ),
    termination_message: str | None = None,
) -> munch.Munch:
    """The result of a query proved to have no solution (one of :data:`NO_SOLUTION`)."""
    if termination_condition not in NO_SOLUTION:
        raise ValueError(f"{termination_condition!r} is not in NO_SOLUTION")
    return map_results(
        [],
        solvetime=solvetime,
        termination_condition=termination_condition,
        termination_message=termination_message,
    )


def has_no_solution(results: munch.Munch) -> bool:
    """Whether ``results`` prove that the query has no solution."""
    return results.termination_condition in NO_SOLUTION


def _drop_impossible(results: munch.Munch) -> munch.Munch:
    """Remove the solutions of probability zero (``log_potential == -inf``).

    The results are changed in place.  If the method had found everything
    asked for (``optimal``) or all there is (``insufficient_solutions``),
    the termination condition becomes ``zero_probability`` without a solution
    left (the method found allowed assignments, all of probability zero), and
    ``insufficient_solutions`` with some left.  A limit is kept: the dropped
    solutions say nothing about those not found.
    """
    solutions = [s for s in results.solutions if s.log_potential != -math.inf]
    dropped = len(results.solutions) - len(solutions)
    if not dropped:
        return results
    results.solutions = solutions
    results.solution = solutions[0] if solutions else None
    if results.termination_condition not in (
        TerminationCondition.optimal,
        TerminationCondition.insufficient_solutions,
    ):
        return results
    if solutions:
        tc = TerminationCondition.insufficient_solutions
        message = (
            f"Found {len(solutions) + dropped} solutions, but {dropped} have "
            f"probability zero and were dropped; {len(solutions)} remain."
        )
    else:
        tc = TerminationCondition.zero_probability
        message = (
            "The solver's best assignment has probability zero, so every "
            "allowed assignment does."
        )
    results.termination_condition = tc
    results.status = STATUS_OF[tc]
    results.termination_message = message
    return results


def score_solutions(
    results: munch.Munch,
    model: Any,
    *,
    evidence: Mapping[Any, Any] | None,
    nodes: Sequence[Any],
) -> munch.Munch:
    """Set ``log_potential`` of the solutions of an MN, BN or DBN query.

    The assignment is the solution's ``states`` plus ``evidence``, restricted
    to ``nodes`` (the nodes of the model, unrolled for a DBN).  A solution
    that does not cover ``nodes`` (a partial MAP query) gets ``None``; one
    of probability zero is dropped.  The ``states`` are put in the order of
    ``nodes``, so that every method returns them in the same order.
    """
    order = {node: i for i, node in enumerate(nodes)}
    for soln in results.solutions:
        soln.states = dict(
            sorted(soln.states.items(), key=lambda kv: order.get(kv[0], len(order)))
        )
        assignment = dict(evidence or {})
        assignment.update(soln.states)
        if all(node in assignment for node in nodes):
            soln.log_potential = log_potential(
                model, {node: assignment[node] for node in nodes}
            )
        else:
            soln.log_potential = None
    return _drop_impossible(results)


def score_hmm_solutions(
    results: munch.Munch,
    hmm: HiddenMarkovModel,
    observed: Sequence[Any] | dict[int, Any],
) -> munch.Munch:
    """Set ``log_potential`` of the solutions of an HMM query.

    ``observed`` is the list of observations (the solutions cover the times
    ``0..len(states) - 1``), or a ``{time: label}`` dict of the observed
    times (the sparse observations of the MVR Viterbi, where an unobserved
    time contributes its transition only).  A solution of probability zero
    is dropped.
    """
    for soln in results.solutions:
        hidden = as_sequence(soln.states, "hidden states")
        if isinstance(observed, dict):
            obs = observed
        else:
            obs = dict(enumerate(observed[: len(hidden)]))
        soln.log_potential = hmm_path_log_potential(hmm, hidden, obs)
    return _drop_impossible(results)

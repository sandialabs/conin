"""The shape of MAP query results.

Every MAP query (:func:`~conin.algorithms.inference.map_query` and the search and solve
functions it dispatches to) returns a ``Munch`` with

``solution``
    The best solution, the first of ``solutions`` (``None`` if none was
    found).
``solutions``
    The solutions found, best first.
``termination_condition``
    ``"ok"``, or why the search stopped (for example
    ``"max_iterations: 10"``).  :data:`INFEASIBLE` if the query has
    no solution: the evidence or the constraints exclude every assignment,
    or leave only assignments of probability zero.  Every method returns
    :func:`no_solution_results` then (``solution`` is ``None`` and
    ``solutions`` empty), except the integer program with
    ``solver="or_topas"``, which raises.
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
from collections.abc import Iterable, Mapping, Sequence
from typing import Any

import munch

from conin.graphical_models import HiddenMarkovModel
from conin.graphical_models.assignments import as_sequence
from conin.algorithms.scoring.assignment import hmm_path_log_potential, log_potential

INFEASIBLE = "infeasible"
"""The ``termination_condition`` of a query without a solution."""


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
    termination_condition: str = "ok",
    **extra: Any,
) -> munch.Munch:
    """The result of a MAP query; ``solution`` is the first of ``solutions``."""
    solutions = list(solutions)
    return munch.Munch(
        solution=solutions[0] if solutions else None,
        solutions=solutions,
        termination_condition=termination_condition,
        solvetime=solvetime,
        **extra,
    )


def no_solution_results(solvetime: float) -> munch.Munch:
    """The result of a query without a solution (:data:`INFEASIBLE`)."""
    return map_results([], solvetime=solvetime, termination_condition=INFEASIBLE)


def _drop_impossible(results: munch.Munch) -> munch.Munch:
    """Remove the solutions of probability zero (``log_potential == -inf``).

    The results are changed in place: without a solution left, they become
    :func:`no_solution_results`.
    """
    solutions = [s for s in results.solutions if s.log_potential != -math.inf]
    if len(solutions) == len(results.solutions):
        return results
    results.solutions = solutions
    results.solution = solutions[0] if solutions else None
    if not solutions:
        results.termination_condition = INFEASIBLE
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

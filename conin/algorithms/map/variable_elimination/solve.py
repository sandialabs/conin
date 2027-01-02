"""Run a variable elimination MAP query and package the result."""

import math
from collections.abc import Collection, Mapping
from typing import Any

import munch

from pyomo.common.timing import TicTocTimer

from conin.algorithms.map.results import (
    RawMapResults,
    RawSolution,
    TerminationCondition,
)
from conin.algorithms.util.variable_elimination import max_product
from conin.io import save_model
from conin.graphical_models import DiscreteMarkovNetwork
from conin.representations.variable_elimination import (
    VariableEliminationRepresentation,
)


def _max_product(
    model: DiscreteMarkovNetwork,
    *,
    variables: Collection[Any] | None,
    evidence: Mapping[Any, Any] | None,
) -> RawMapResults:
    """MAP query on a Markov network with variable elimination (unfinished results).

    ``variables`` are the query variables (default: every node not in
    ``evidence``); the other nodes that are not evidence are summed out.
    The solution's ``log_potential`` is the log of the maximized sum.
    Evidence (with the constraint factors) of probability zero gives no
    solution.
    """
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
    return RawMapResults(
        solutions=[RawSolution(states=states, log_potential=value)],
        solve_time=solve_time,
    )


def _solve_variable_elimination(
    repn: VariableEliminationRepresentation, q: munch.Munch
) -> RawMapResults:
    """Solve a MAP query on a ``"variable_elimination"`` representation of an MN, BN or DBN.

    ``q`` is the query of :func:`~conin.algorithms.map.full_map.fmap_query` or
    :func:`~conin.algorithms.map.marginal_map.mmap_query` (the
    :class:`~conin.representations.MAPQueryData` ``query`` and
    ``options``).  The options are
    ``write_uai_file`` (save the factor model, with the constraint factors,
    to this file) and ``solution_with_evidence`` (add the evidence to
    ``solution.states``, as for the integer program and toulbar2).  An HMM is
    solved as its unrolled DBN
    (:func:`~conin.algorithms.map.full_map.hmm_results.solve_unrolled_hmm`).
    """
    o = q.options
    write_uai_file = o.write_uai_file
    solution_with_evidence = o.get("solution_with_evidence")

    if write_uai_file:
        save_model(repn.ve_model, write_uai_file)
    model = repn.ve_model
    q.progress(
        f"Eliminating variables: {len(model.nodes)} variables, "
        f"{len(model.factors)} factors"
    )
    evidence = q.query.evidence
    raw = _max_product(model, variables=q.query.variables, evidence=evidence)
    q.progress(f"Solved: {raw.termination_condition.value}")
    if solution_with_evidence and evidence:
        raw.map_states(lambda s: {**s.states, **evidence})
    return raw

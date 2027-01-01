"""Solve the marginal MAP MINLP of the ``"pyomo_mmap_minlp"`` representations."""

from collections.abc import Callable
from typing import Any

import munch
import numpy as np
import pyomo.environ as pe
from pyomo.common.timing import TicTocTimer

from conin.algorithms.map.full_map.pyomo.solve import solve_model
from conin.algorithms.map.results import (
    RawMapResults,
    RawSolution,
    TerminationCondition,
)
from conin.algorithms.map.marginal_map.results import MarginalMapSolution
from conin.exceptions import InfeasibleQueryError
from conin.representations.pyomo import PyomoMMAPMINLPRepresentation


def _solver(name: str) -> Any:
    """The Pyomo solver ``name``.

    Raises
    ------
    RuntimeError
        If it is not available.
    """
    opt = pe.SolverFactory(name)
    if not opt.available(exception_flag=False):
        raise RuntimeError(
            f"The MINLP solver {name!r} is not available; install it (gurobi >= 12 "
            "for 'gurobi_direct_minlp') or pass solver="
        )
    return opt


def _solve_mmap_minlp(
    repn: PyomoMMAPMINLPRepresentation,
    q: munch.Munch,
    *,
    evidence: dict[Any, Any] | None,
    log_potential: Callable[[dict[Any, Any]], float],
) -> RawMapResults:
    """Solve a marginal MAP query on a ``"pyomo_mmap_minlp"`` representation.

    ``evidence`` is ``{node: state}`` on the nodes of ``repn``, and
    ``log_potential(assignment)`` scores a total assignment of these nodes.  The
    ``states`` of the solution are ``{node: state}`` for the query variables.
    Its ``log_potential`` is the log-marginal, computed from the factors at the
    solution, so it does not have the error of the solver's tolerances.
    """
    o = q.options
    solver, solver_options = o.solver, o.solver_options
    solver_output, shift = o.solver_output, o.W
    opt = _solver(solver)
    if solver_options:
        opt.options = solver_options

    q.progress("Building the marginal MAP MINLP")
    try:
        model = repn.create_model(evidence=evidence, variables=q.variables, W=shift)
    except InfeasibleQueryError:
        q.progress("Every scenario is infeasible or has probability zero")
        return RawMapResults.none(None)
    q.progress(
        f"Built: {model.nvariables()} variables, {model.nconstraints()} constraints, "
        f"{len(model.y)} scenarios"
    )

    q.progress(f"Solving with {solver}")
    timer = TicTocTimer()
    timer.tic(None)
    _, tc, message = solve_model(opt, model, tee=solver_output)
    solve_time = timer.toc(None)
    q.progress(f"Solved: {tc.value}")
    if tc != TerminationCondition.optimal:
        return RawMapResults.none(solve_time, tc, message)

    states = {
        node: state.value
        for (node, state), var in model.V.items()
        if pe.value(var) > 0.5
    }
    return RawMapResults(
        solutions=[
            RawSolution(
                states=states,
                solver_objective=pe.value(model.o),
                log_potential=_log_marginal(
                    model, {**states, **(evidence or {})}, log_potential
                ),
            )
        ],
        solve_time=solve_time,
        termination_condition=tc,
        termination_message=message,
        solution_class=MarginalMapSolution,
    )


def _log_marginal(
    model: Any,
    states: dict[Any, Any],
    log_potential: Callable[[dict[Any, Any]], float],
) -> float:
    """The log-marginal of the query and evidence ``states``.

    The MINLP scales each factor to sum to 1.  The scale is the same for every
    assignment, so it is found from the most likely scenario, which
    ``log_potential`` scores on the model itself.
    """
    data = model._mmap_data
    rho = data.scenario_log_values(states)
    best = int(np.argmax(rho))
    scale = log_potential({**states, **data.scenario_states(best)}) - rho[best]
    return float(np.logaddexp.reduce(rho) + scale)

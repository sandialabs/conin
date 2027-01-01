"""Solve the marginal MAP MINLP of the ``"pyomo_mmap_minlp"`` representations."""

from collections.abc import Callable
from typing import Any

import munch
import numpy as np
import pyomo.environ as pe

from conin.algorithms.map.full_map.pyomo.solve import _solve_ip_model
from conin.algorithms.map.results import RawMapResults
from conin.exceptions import InfeasibleQueryError
from conin.representations.pyomo import PyomoMMAPMINLPRepresentation


def _solve_mmap_minlp(
    repn: PyomoMMAPMINLPRepresentation,
    q: munch.Munch,
    *,
    log_potential: Callable[[dict[Any, Any]], float],
) -> RawMapResults:
    """Solve a marginal MAP query on a ``"pyomo_mmap_minlp"`` representation.

    ``q`` is the query of :func:`~conin.algorithms.map.marginal_map.mmap_query`
    (``variables``, ``evidence`` and ``options``), with the evidence on the
    nodes of ``repn``.  The MINLP has the indicators ``model.V`` and the
    objective ``model.o`` of the full MAP integer programs, so it is solved by
    the same function, with a solver that supports ``exp``.  Its indicators
    are those of the query variables, so ``solution_with_evidence`` adds the
    evidence here.

    ``log_potential(assignment)`` scores a total assignment of the nodes of
    ``repn``.  The ``log_potential`` of the solution is its log-marginal,
    computed from the factors at the solution, so it does not have the error
    of the solver's tolerances.

    Raises
    ------
    RuntimeError
        If the solver is not available.
    """
    o = q.options
    solver, solver_options = o.solver, o.solver_options
    solver_output = o.solver_output
    solution_with_evidence = o.get("solution_with_evidence")

    # Checked before building the model, which can be large.
    if not pe.SolverFactory(solver).available(exception_flag=False):
        raise RuntimeError(
            f"The MINLP solver {solver!r} is not available; "
            "'gurobi_direct_minlp' needs gurobipy 12 or later"
        )

    q.progress("Building the marginal MAP MINLP")
    try:
        model = repn.create_model(evidence=q.evidence, variables=q.variables)
    except InfeasibleQueryError:
        q.progress("Every assignment is infeasible or has probability zero")
        return RawMapResults.none(None)
    q.progress(
        f"Built: {model.nvariables()} variables, {model.nconstraints()} constraints, "
        f"{len(model.y)} scenarios"
    )
    raw = _solve_ip_model(
        model,
        progress=q.progress,
        solver=solver,
        solver_output=solver_output,
        solver_options=solver_options,
    )
    for soln in raw.solutions:
        soln.log_potential = _log_marginal(
            model, {**soln.states, **(q.evidence or {})}, log_potential
        )
    if solution_with_evidence and q.evidence:
        raw.map_states(lambda s: {**s.states, **q.evidence})
    return raw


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

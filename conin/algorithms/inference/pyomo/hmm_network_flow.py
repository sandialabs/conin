"""Solve the HMM network-flow integer program (``ip_formulation="network_flow"``).

The model is built by the ``"pyomo_network_flow"`` representation
(:mod:`conin.representations.pyomo.hmm_network_flow`).
"""

import logging
import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, ClassVar

import munch

from conin.config import mip_solver
from conin.exceptions import (
    InfeasibleQueryError,
    InvalidInputError,
)
from conin.graphical_models import HiddenMarkovModel
from conin.algorithms.inference.hmm_results import key_solutions_by_time
from conin.algorithms.inference.pyomo.solve import (
    check_num_solutions,
    requested_solutions,
    solve_model,
    solve_with_or_topas,
)
from conin.representations.pyomo import PyomoNetworkFlowHMMRepresentation
from conin.algorithms.inference.results import (
    MapSolution,
    RawMapResults,
    RawSolution,
    TerminationCondition,
)

import pyomo.environ as pyo
from pyomo.common.timing import tic, toc, TicTocTimer
from pyomo.contrib.alternative_solutions.aos_utils import get_model_variables

logger = logging.getLogger("conin")


def _solver_factory(
    solver: str | None, solver_options: Mapping[str, Any] | None
) -> Any:
    """The Pyomo solver ``solver``, with the options ``solver_options`` (a dict or ``None``)."""
    opt = pyo.SolverFactory(mip_solver(solver))
    if solver_options:
        opt.options = dict(solver_options)
    return opt


@dataclass(frozen=True, kw_only=True)
class NetworkFlowSolution(MapSolution):
    """A solution of the network-flow integer program (:func:`_ip_inference`).

    A :class:`~conin.algorithms.inference.results.MapSolution` with
    ``variables``: the model variables with a nonzero value, by name (a
    read-only dict).
    """

    FROZEN_FIELDS: ClassVar[tuple[str, ...]] = ("states", "variables")

    variables: dict[str, float]


def _solve_network_flow(
    repn: PyomoNetworkFlowHMMRepresentation, q: munch.Munch
) -> RawMapResults:
    """Solve a MAP query on the ``"pyomo_network_flow"`` representation of an HMM.

    ``q`` is the query of :func:`~conin.algorithms.inference.map_query`.  Without
    constraints the model is solved with :func:`_lp_inference`, with
    constraints or with ``solver="or_topas"`` (which enumerates binary
    solutions) with :func:`_ip_inference`; ``q.options`` are their options.
    """
    o = q.options
    options = dict(
        solver=o.solver, solver_options=o.solver_options, debug=o.debug, quiet=o.quiet
    )
    if repn.constraints or o.solver == "or_topas":
        raw = _ip_inference(
            repn,
            observed=q.observed,
            num_solutions=o.num_solutions,
            topas_method=o.get("topas_method"),
            **options,
        )
    else:
        raw = _lp_inference(
            repn, observed=q.observed, num_solutions=o.num_solutions, **options
        )
    if isinstance(q.evidence, dict):
        key_solutions_by_time(raw)
    return raw


def _lp_inference(
    repn: PyomoNetworkFlowHMMRepresentation,
    *,
    observed: list[Any],
    num_solutions: int = 1,
    solver: str | None = None,
    solver_options: Mapping[str, Any] | None = None,
    debug: bool = False,
    quiet: bool = True,
) -> RawMapResults:
    """Solve the network-flow LP of an unconstrained HMM (``num_solutions`` must be 1)."""
    if num_solutions != 1:
        raise InvalidInputError(
            "lp_inference finds one solution; num_solutions must be 1, got "
            f"{num_solutions}"
        )

    if debug:
        tic("Generating Model - START")
    timer = TicTocTimer()
    timer.tic(None)
    try:
        M, data = repn.create_model(observed=observed)
    except InfeasibleQueryError as e:
        # The observations have probability zero: there is no hidden path.
        return RawMapResults.none(
            timer.toc(None),
            TerminationCondition.zero_probability,
            str(e),
        )
    if debug:
        toc("Generating Model - STOP")
    if debug:
        tic("Optimizing Model - START")
    opt = _solver_factory(solver, solver_options)

    timer.tic(None)
    res, tc, message = solve_model(opt, M, tee=not quiet)
    solve_time = timer.toc(None)

    if tc != TerminationCondition.optimal:
        return RawMapResults.none(solve_time, tc, message)
    if debug:
        toc("Optimizing Model - STOP")

    T = len(observed)

    objective = pyo.value(M.hmm.o)
    hidden: list[Any] = ["__UNKNOWN__"] * T
    for t in range(T):
        for a in data.hmm.A:
            if pyo.value(M.hmm.x[t, a]) > 0.5:
                hidden[t] = data.hmm.hidden_states[a]
        assert (
            hidden[t] != "__UNKNOWN__"
        ), f"ERROR: Unexpected missing hidden state at time step {t}"

    ans = RawMapResults(
        solutions=[RawSolution(states=hidden, solver_objective=objective)],
        solve_time=solve_time,
    )
    if debug:
        print(f"E: {len(data.hmm.E)}")
        print(f"F: {len(data.hmm.F)}")
        print(f"G: {len(data.hmm.G)}")
        print(f"GG: {len(data.hmm.GG)}")
        print(f"FF: {len(data.hmm.FF)}")
        print(f"T: {len(data.T)}")
        print(f"A: {len(data.hmm.A)}")
    return ans


def _ip_inference(
    repn: PyomoNetworkFlowHMMRepresentation,
    *,
    observed: list[Any],
    solver: str | None = None,
    solver_options: Mapping[str, Any] | None = None,
    debug: bool = False,
    quiet: bool = True,
    num_solutions: int = 1,
    topas_method: str = "balas",
) -> RawMapResults:
    """Solve the network-flow integer program of a constrained HMM (or with ``solver="or_topas"``)."""
    check_num_solutions(solver, num_solutions)
    hmm = repn.hidden_markov_model
    if debug:
        tic("Generating Model - START")
    build_timer = TicTocTimer()
    build_timer.tic(None)
    try:
        M, data = repn.create_model(observed=observed)
    except InfeasibleQueryError as e:
        # The observations have probability zero: there is no hidden path.
        return RawMapResults.none(
            build_timer.toc(None),
            TerminationCondition.zero_probability,
            str(e),
        )
    T = len(observed)
    if debug:
        toc("Generating Model - STOP")
    if solver == "or_topas":
        if debug:
            tic("Optimizing Model with OR_TOPAS - START")

        aos_solutions, solve_time, tc, message = solve_with_or_topas(
            M,
            solver_options,
            tee=not quiet,
            num_solutions=num_solutions,
            topas_method=topas_method,
        )

        if debug:
            toc("Optimizing Model with OR_TOPAS - STOP")

        solutions = [
            parse_aos_solution_pyomo_ip_inference(
                aos_solution=aos_solution, M=M, hmm=hmm, T=T, data=data
            )
            for aos_solution in aos_solutions
        ]
    else:
        # this is solver != "or_topas"
        if debug:
            tic("Optimizing Model - START")
        opt = _solver_factory(solver, solver_options)

        timer = TicTocTimer()
        timer.tic(None)
        res, tc, message = solve_model(opt, M, tee=not quiet)
        solve_time = timer.toc(None)

        if tc != TerminationCondition.optimal:
            return RawMapResults.none(solve_time, tc, message)
        if debug:
            toc("Optimizing Model - STOP")

        # We are maximizing, so the lower bound is the best incumbent found
        # by the solver.
        objective = res["Problem"][0]["Lower bound"]

        solutions = [
            parse_model_solution_pyomo_ip_inference(
                M=M, hmm=hmm, T=T, objective=objective, data=data
            )
        ]

    if debug:
        print(f"E: {len(data.hmm.E)}")
        print(f"F: {len(data.hmm.F)}")
        print(f"Gt: {len(data.hmm.Gt)}")
        print(f"Ge: {len(data.hmm.Ge)}")
        print(f"GG: {len(data.hmm.GG)}")
        print(f"FF: {len(data.hmm.FF)}")
        print(f"T: {len(data.T)}")
        print(f"A: {len(data.hmm.A)}")

    return RawMapResults(
        solutions=solutions,
        solve_time=solve_time,
        termination_condition=tc,
        termination_message=message,
        num_requested=requested_solutions(solver, num_solutions, tc),
        solution_class=NetworkFlowSolution,
    )


def parse_model_solution_pyomo_ip_inference(
    M: Any, hmm: HiddenMarkovModel, T: int, objective: float, *, data: munch.Munch
) -> RawSolution:
    hidden: list[Any] = ["__UNKNOWN__"] * T
    for t in range(T):
        for a in data.hmm.A:
            if pyo.value(M.hmm.x[t, a]) > 0.5:
                hidden[t] = data.hmm.hidden_states[a]
        assert (
            hidden[t] != "__UNKNOWN__"
        ), f"ERROR: Unexpected missing hidden state at time step {t}"

    model_variables = get_model_variables(M, include_fixed=True)
    variables = {
        str(v): pyo.value(v) for v in model_variables if math.fabs(pyo.value(v)) > 1e-3
    }

    return RawSolution(
        states=hidden, solver_objective=objective, fields=dict(variables=variables)
    )


def parse_aos_solution_pyomo_ip_inference(
    aos_solution: Any, M: Any, hmm: HiddenMarkovModel, T: int, *, data: munch.Munch
) -> RawSolution:
    obj_list = aos_solution._objectives
    assert len(obj_list) > 0, "Solution in parse_aos_solution has empty objective list"
    # this implicitly forces an assumption that there is only 1 objective
    objective = obj_list[0].value
    hidden: list[Any] = ["__UNKNOWN__"] * T
    for t in range(T):
        for a in data.hmm.A:
            aos_var_hmm_x_t_a = aos_solution.variable(M.hmm.x[t, a].name)
            if aos_var_hmm_x_t_a.value > 0.5:
                hidden[t] = data.hmm.hidden_states[a]
        assert (
            hidden[t] != "__UNKNOWN__"
        ), f"ERROR: Unexpected missing hidden state at time step {t}"

    model_variables = aos_solution._variables
    variables = {
        aos_var.name: aos_var.value
        for aos_var in model_variables
        if math.fabs(aos_var.value) > 1e-3
    }

    return RawSolution(
        states=hidden, solver_objective=objective, fields=dict(variables=variables)
    )

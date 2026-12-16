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
from conin.constrained_models import ConstrainedGraphicalModel
from conin.exceptions import (
    InfeasibleQueryError,
    InvalidInputError,
)
from conin.graphical_models import HiddenMarkovModel
from conin.graphical_models.assignments import TimeSequence, as_sequence
from conin.algorithms.inference.hmm_results import key_solutions_by_time
from conin.algorithms.inference.pyomo.solve import (
    requested_solutions,
    solve_model,
    solve_with_or_topas,
)
from conin.representations.methods import reject_options_not_taken
from conin.representations.pyomo import PyomoNetworkFlowHMMRepresentation
from conin.algorithms.inference.results import (
    map_results,
    MapQueryResults,
    MapSolution,
    no_solution_results,
    score_hmm_solutions,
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
    """A solution of the network-flow integer program (:func:`ip_inference`).

    A :class:`~conin.algorithms.inference.results.MapSolution` with
    ``variables``: the model variables with a nonzero value, by name (a
    read-only dict).
    """

    FROZEN_FIELDS: ClassVar[tuple[str, ...]] = ("states", "variables")

    variables: dict[str, float]


def _solve_network_flow(
    repn: PyomoNetworkFlowHMMRepresentation, q: munch.Munch
) -> MapQueryResults:
    """Solve a MAP query on the ``"pyomo_network_flow"`` representation of an HMM.

    ``q`` is the query of :func:`~conin.algorithms.inference.map_query`.  Without
    constraints the model is solved with :func:`lp_inference`, with
    constraints or with ``solver="or_topas"`` (which enumerates binary
    solutions) with :func:`ip_inference`; ``q.options`` are their options
    (``use_cut_generation`` is ignored with a warning).
    """
    options = dict(q.options)
    if options.pop("use_cut_generation", None):
        logger.warning(
            "Cut generation is not supported for the HMM 'network_flow' integer programming formulation"
        )
    if repn.constraints or options.get("solver") == "or_topas":
        infer = _ip_inference
    else:
        infer = _lp_inference
    reject_options_not_taken(
        infer,
        options,
        "map_query(method='integer_program', ip_formulation='network_flow')",
        passed=("observed",),
    )
    results = infer(repn, observed=q.observed, **options)
    if isinstance(q.evidence, dict):
        results = key_solutions_by_time(results)
    return results


def lp_inference(
    *,
    hmm: HiddenMarkovModel,
    observed: TimeSequence,
    num_solutions: int = 1,
    solver: str | None = None,
    solver_options: Mapping[str, Any] | None = None,
    debug: bool = False,
    quiet: bool = True,
) -> MapQueryResults:
    """Solve the network-flow model of an unconstrained HMM.

    Parameters
    ----------
    hmm : HiddenMarkovModel
    observed : list
        Observed labels: a non-empty list or tuple (or a dict keyed by
        ``0..T-1``); anything else raises ``InvalidInputError``.
    num_solutions : int, optional
        Must be ``1``.
    solver, solver_options, debug, quiet
        The Pyomo solver name (default: ``conin.config.default_mip_solver``),
        its options (set as ``opt.options``), debug output and solver
        output.

    Returns
    -------
    MapQueryResults
        ``solution``, ``solutions``, ``status``, ``termination_condition``,
        ``termination_message`` and
        ``solvetime``; the solution has ``states`` (the hidden states),
        ``log_potential`` (``log P(hidden, observed)``) and
        ``solver_objective`` (the LP objective).  See
        :mod:`conin.algorithms.inference.results`.  If the observations have
        probability zero, there is no solution (``solution`` is ``None``).
    """
    repn = ConstrainedGraphicalModel(hmm).representation("pyomo_network_flow")
    return _lp_inference(
        repn,
        observed=as_sequence(observed, "observed sequence"),
        num_solutions=num_solutions,
        solver=solver,
        solver_options=solver_options,
        debug=debug,
        quiet=quiet,
    )


def _lp_inference(
    repn: PyomoNetworkFlowHMMRepresentation,
    *,
    observed: list[Any],
    num_solutions: int = 1,
    solver: str | None = None,
    solver_options: Mapping[str, Any] | None = None,
    debug: bool = False,
    quiet: bool = True,
) -> MapQueryResults:
    """:func:`lp_inference` on a ``"pyomo_network_flow"`` representation."""
    if num_solutions != 1:
        raise InvalidInputError(
            "lp_inference finds one solution; num_solutions must be 1, got "
            f"{num_solutions}"
        )

    hmm = repn.hidden_markov_model
    if debug:
        tic("Generating Model - START")
    timer = TicTocTimer()
    timer.tic(None)
    try:
        M, data = repn.create_model(observed=observed)
    except InfeasibleQueryError as e:
        # The observations have probability zero: there is no hidden path.
        return no_solution_results(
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
    solvetime = timer.toc(None)

    if tc != TerminationCondition.optimal:
        return map_results(
            [],
            solvetime=solvetime,
            termination_condition=tc,
            termination_message=message,
        )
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

    ans = map_results(
        [MapSolution(states=hidden, solver_objective=objective)], solvetime=solvetime
    )
    ans = score_hmm_solutions(ans, hmm, observed)
    if debug:
        ans.extra.hmm = hmm
        ans.extra.M = M
        print(f"E: {len(data.hmm.E)}")
        print(f"F: {len(data.hmm.F)}")
        print(f"G: {len(data.hmm.G)}")
        print(f"GG: {len(data.hmm.GG)}")
        print(f"FF: {len(data.hmm.FF)}")
        print(f"T: {len(data.T)}")
        print(f"A: {len(data.hmm.A)}")
    return ans


def ip_inference(
    *,
    hmm: ConstrainedGraphicalModel,
    observed: TimeSequence,
    solver: str | None = None,
    solver_options: Mapping[str, Any] | None = None,
    debug: bool = False,
    quiet: bool = True,
) -> MapQueryResults:
    """Solve the network-flow model of a constrained HMM.

    Parameters
    ----------
    hmm : ConstrainedGraphicalModel (of an HMM)
        Its constraints must be of the families ``"pyomo"`` and
        ``"smoek"`` (or none).
    observed : list
        Observed labels: a non-empty list or tuple (or a dict keyed by
        ``0..T-1``); anything else raises ``InvalidInputError``.
    solver, solver_options, debug, quiet
        The Pyomo solver name (default: ``conin.config.default_mip_solver``;
        ``"or_topas"`` enumerates several solutions),
        its options, debug output and solver output.

    Returns
    -------
    MapQueryResults
        ``solution``, ``solutions``, ``status``, ``termination_condition``,
        ``termination_message`` and
        ``solvetime``; each solution has ``states`` (the hidden states),
        ``log_potential`` (``log P(hidden, observed)``),
        ``solver_objective`` (the IP objective) and ``variables`` (the
        nonzero model variables).  See :mod:`conin.algorithms.inference.results`.
        If the observations or the constraints exclude every hidden
        sequence, there is no solution (``solution`` is ``None``).
    """
    return _ip_inference(
        hmm.representation("pyomo_network_flow"),
        observed=as_sequence(observed, "observed sequence"),
        solver=solver,
        solver_options=solver_options,
        debug=debug,
        quiet=quiet,
    )


def _ip_inference(
    repn: PyomoNetworkFlowHMMRepresentation,
    *,
    observed: list[Any],
    solver: str | None = None,
    solver_options: Mapping[str, Any] | None = None,
    debug: bool = False,
    quiet: bool = True,
) -> MapQueryResults:
    """:func:`ip_inference` on a ``"pyomo_network_flow"`` representation."""
    hmm = repn.hidden_markov_model
    if debug:
        tic("Generating Model - START")
    build_timer = TicTocTimer()
    build_timer.tic(None)
    try:
        M, data = repn.create_model(observed=observed)
    except InfeasibleQueryError as e:
        # The observations have probability zero: there is no hidden path.
        return no_solution_results(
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

        aos_solutions, solvetime, tc, message = solve_with_or_topas(
            M, solver_options, tee=not quiet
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
        solvetime = timer.toc(None)

        if tc != TerminationCondition.optimal:
            return map_results(
                [],
                solvetime=solvetime,
                termination_condition=tc,
                termination_message=message,
            )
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

    results = map_results(
        solutions,
        solvetime=solvetime,
        termination_condition=tc,
        termination_message=message,
        num_requested=requested_solutions(solver, solver_options, tc),
    )
    return score_hmm_solutions(results, hmm, observed)


def parse_model_solution_pyomo_ip_inference(
    M: Any, hmm: HiddenMarkovModel, T: int, objective: float, *, data: munch.Munch
) -> NetworkFlowSolution:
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

    return NetworkFlowSolution(
        states=hidden, solver_objective=objective, variables=variables
    )


def parse_aos_solution_pyomo_ip_inference(
    aos_solution: Any, M: Any, hmm: HiddenMarkovModel, T: int, *, data: munch.Munch
) -> NetworkFlowSolution:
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

    return NetworkFlowSolution(
        states=hidden, solver_objective=objective, variables=variables
    )

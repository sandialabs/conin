"""Generic solve and solution parsing for the Pyomo MAP query models.

The models are built by the ``"pyomo"`` and ``"pyomo_strictly_feasible"``
representations (:mod:`conin.representations.pyomo`); this module only solves them.
"""

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import munch
import pyomo.environ as pe
from pyomo.common.timing import TicTocTimer

from conin.config import mip_solver
from conin.exceptions import InvalidInputError
from conin.algorithms.inference.query_checks import reject_partial_query
from conin.algorithms.inference.results import (
    MapQueryResults,
    RawMapResults,
    RawSolution,
    TerminationCondition,
)
from conin.representations.pyomo import (
    C5LazyCutGenerator,
    PyomoFactorRepresentation,
    PyomoStrictlyFeasibleFactorRepresentation,
)
from conin.util import try_import

with try_import() as or_topas_available:
    import or_topas.aos as aos


_INFEASIBLE = (
    pe.TerminationCondition.infeasible,
    pe.TerminationCondition.infeasibleOrUnbounded,
)

_LIMITS = {
    pe.TerminationCondition.maxTimeLimit: TerminationCondition.max_time,
    pe.TerminationCondition.maxIterations: TerminationCondition.max_iterations,
}


def termination_of(res: Any) -> tuple[TerminationCondition, str | None]:
    """Return the conin termination condition of the Pyomo solver results ``res``.

    The MAP integer programs drop the zero-probability rows of the factors
    and are bounded (binary variables), so an infeasible (or
    ``infeasibleOrUnbounded``) model is ``infeasible_or_zero_probability``.
    A time or iteration limit is ``max_time`` or ``max_iterations`` (the
    incumbent is not loaded), any other non-optimal termination
    ``solver_error``.  The second element is the message (``None`` for the
    default).
    """
    tc = res.solver.termination_condition
    if tc in _INFEASIBLE:
        return TerminationCondition.infeasible_or_zero_probability, None
    if pe.check_optimal_termination(res):
        return TerminationCondition.optimal, None
    detail = f"status {res.solver.status}, termination condition {tc}"
    if tc in _LIMITS:
        return _LIMITS[tc], f"The MIP solver stopped at a limit ({detail})."
    message = getattr(res.solver, "message", None)
    return TerminationCondition.solver_error, (
        f"The MIP solver failed ({detail})" + (f": {message}" if message else ".")
    )


def infeasible_condition(model: Any, tc: TerminationCondition) -> TerminationCondition:
    """Return ``infeasible`` for an infeasible strictly feasible ``model``, else ``tc``.

    :func:`termination_of` cannot tell an infeasible MAP integer program
    from one whose zero-probability rows were left out
    (``infeasible_or_zero_probability``).  A ``"pyomo_strictly_feasible"``
    model keeps those rows (``model.strictly_feasible``), so when it is
    infeasible the evidence or the constraints exclude every assignment.
    """
    if (
        tc == TerminationCondition.infeasible_or_zero_probability
        and model.strictly_feasible
    ):
        return TerminationCondition.infeasible
    return tc


def solve_model(
    opt: Any, model: Any, *, tee: bool = False
) -> tuple[Any, TerminationCondition, str | None]:
    """Solve ``model`` with the (non-persistent) solver ``opt``.

    Returns ``(results, termination_condition, message)``
    (:func:`termination_of`).  The solution is loaded into ``model`` only if
    it is optimal: the newer Pyomo interfaces (``"highs"``,
    ``"appsi_highs"``) raise when asked to load the solution of an
    infeasible model, so it is not loaded during the solve.
    """
    res = opt.solve(model, tee=tee, load_solutions=False)
    tc, message = termination_of(res)
    if tc == TerminationCondition.optimal:
        model.solutions.load_from(res)
    return res, tc, message


def check_solver_options(
    solver: str, solver_options: Mapping[str, Any] | None, conin_sets: Mapping[str, Any]
) -> None:
    """Raise if ``solver_options`` sets an option that CONIN sets itself.

    ``conin_sets`` are the options CONIN gives ``solver`` in this solve (name
    -> value, or ``None`` for an option CONIN always sets).  A key with the
    value CONIN sets is allowed; Gurobi's parameter names are compared
    without case, as Gurobi does.
    """
    fold = str.lower if solver == "gurobi" else (lambda name: name)
    ours = {fold(name): (name, value) for name, value in conin_sets.items()}
    for key, value in (solver_options or {}).items():
        if not isinstance(key, str) or fold(key) not in ours:
            continue
        name, conin_value = ours[fold(key)]
        if conin_value is not None and value == conin_value:
            continue
        hint = _CONIN_OPTION_HINTS.get(name)
        raise InvalidInputError(
            f"solver_options sets {key!r}, which CONIN sets for solver={solver!r}"
            + (f": use the option {hint} instead" if hint else "")
        )


# Solver options that are CONIN options -> how to set them.
_CONIN_OPTION_HINTS = {
    "num_solutions": "num_solutions=",
    "tee": "tee=",
    "topas_method": "topas_method=",
    "LazyConstraints": "use_cut_generation=",
    "PreCrush": "c5_user_cuts=",
}


def check_num_solutions(solver: str | None, num_solutions: int) -> None:
    """Raise unless ``num_solutions`` is 1 or the solver is or_topas."""
    if num_solutions != 1 and solver != "or_topas":
        raise InvalidInputError(
            f"num_solutions={num_solutions} needs solver='or_topas' "
            f"(solver={solver!r} finds one solution)"
        )


def solve_with_or_topas(
    model: Any,
    solver_options: Mapping[str, Any] | None,
    *,
    tee: bool = False,
    num_solutions: int = 1,
    topas_method: str = "balas",
) -> tuple[list[Any], float, TerminationCondition, str | None]:
    """Enumerate the ``num_solutions`` best solutions of the Pyomo ``model`` with or_topas.

    ``topas_method`` is ``"balas"`` (``or_topas.aos.enumerate_binary_solutions``)
    or ``"gurobi_solution_pool"`` (``or_topas.aos.gurobi_generate_solutions``);
    ``solver_options`` are passed to it as they are, so they may not set
    ``num_solutions``, ``tee`` or ``topas_method``.

    Returns
    -------
    tuple
        ``(solutions, solve_time, termination_condition, message)``: the
        or_topas solutions and the time spent in or_topas.  The condition is
        ``infeasible_or_zero_probability`` if or_topas finds no solution,
        ``insufficient_solutions`` if it finds fewer than the
        ``num_solutions``, ``solver_error`` if
        its first solve is not optimal for another reason, else
        ``optimal``.

    Raises
    ------
    ImportError
        If or_topas is not installed.
    InvalidInputError
        For an unknown ``topas_method``, or ``solver_options`` that set a
        CONIN option.
    """
    if not or_topas_available:
        raise ImportError("solver='or_topas' needs or_topas, which is not installed")
    check_solver_options(
        "or_topas",
        solver_options,
        {"num_solutions": None, "tee": None, "topas_method": None},
    )
    if topas_method == "balas":
        generate = aos.enumerate_binary_solutions
    elif topas_method == "gurobi_solution_pool":
        generate = aos.gurobi_generate_solutions
    else:
        raise InvalidInputError(f"Asked for {topas_method=}, which is not supported")

    solver_timer = TicTocTimer()
    solver_timer.tic(None)
    try:
        aos_pm = generate(
            model, num_solutions=num_solutions, tee=tee, **(solver_options or {})
        )
    except Exception as e:
        # or_topas raises a bare Exception when its first solve is not
        # optimal ("No-good cut analysis cannot be applied, ...").
        if type(e) is not Exception or "cannot be applied" not in str(e):
            raise
        solve_time = solver_timer.toc(None)
        if "TerminationCondition = infeasible" in str(e):
            return (
                [],
                solve_time,
                TerminationCondition.infeasible_or_zero_probability,
                None,
            )
        return (
            [],
            solve_time,
            TerminationCondition.solver_error,
            f"The 'or_topas' solver failed: {e}",
        )
    solve_time = solver_timer.toc(None)
    solutions = list(aos_pm.solutions)
    if not solutions:
        return [], solve_time, TerminationCondition.infeasible_or_zero_probability, None
    asked = num_solutions
    if len(solutions) < asked:
        return (
            solutions,
            solve_time,
            TerminationCondition.insufficient_solutions,
            f"Asked or_topas for {asked} solutions, but it found only "
            f"{len(solutions)}: every other assignment is infeasible, has "
            "probability zero, or is outside the requested optimality gap.",
        )
    return solutions, solve_time, TerminationCondition.optimal, None


@dataclass(frozen=True, kw_only=True)
class CutStats:
    """The cuts added by the integer program's cut generation."""

    num_lazy_cuts: int
    num_user_cuts: int


@dataclass(frozen=True, kw_only=True)
class IntegerProgramResults(MapQueryResults):
    """The results of the integer program on a Markov network, BN or DBN.

    A :class:`~conin.algorithms.inference.results.MapQueryResults` with
    ``cut_stats``: the :class:`CutStats` of cut generation
    (``use_cut_generation=True``), else ``None``.
    """

    cut_stats: CutStats | None = None


def requested_solutions(
    solver: str | None, num_solutions: int, tc: TerminationCondition
) -> int | None:
    """The ``num_requested`` of the results: or_topas's ``num_solutions``.

    ``None`` (the default of ``MapQueryResults.of``) for the other solvers
    and for results without solutions.
    """
    if solver != "or_topas" or tc not in (
        TerminationCondition.optimal,
        TerminationCondition.insufficient_solutions,
    ):
        return None
    return num_solutions


def _solve_pyomo(
    repn: PyomoFactorRepresentation | PyomoStrictlyFeasibleFactorRepresentation,
    q: munch.Munch,
) -> RawMapResults:
    """Solve a MAP query on a ``"pyomo"`` or ``"pyomo_strictly_feasible"`` representation of an MN, BN or DBN.

    ``q`` is the query of :func:`~conin.algorithms.inference.map_query` (``variables``,
    ``evidence``, ``timing`` and ``options``).  The options are
    ``use_cut_generation`` (omit the c5 constraints and generate them as cuts
    with gurobi) and the options of :func:`_solve_ip_model`.
    An HMM is solved as its unrolled DBN
    (:func:`~conin.algorithms.inference.hmm_results.solve_unrolled_hmm`).  The solutions
    are not scored here (``log_potential`` is ``None``): ``map_query`` scores
    them.
    """
    o = q.options
    reject_partial_query(q.variables, repn.nodes)
    model = repn.create_model(
        evidence=q.evidence,
        omit_c5=o.use_cut_generation,
        timing=q.timing,
    )
    return _solve_ip_model(
        model,
        timing=q.timing,
        evidence=q.evidence,
        solver=o.solver,
        tee=o.tee,
        solution_with_evidence=o.get("solution_with_evidence"),
        solver_options=o.solver_options,
        write_lp_file=o.get("write_lp_file"),
        num_solutions=o.num_solutions,
        topas_method=o.get("topas_method"),
        c5_user_cuts=o.get("c5_user_cuts"),
        c5_cut_tol=o.get("c5_cut_tol"),
        c5_max_cuts_per_node=o.get("c5_max_cuts_per_node"),
    )


def _solve_ip_model(
    model: Any,
    *,
    solver: str | None = None,
    tee: bool = False,
    solution_with_evidence: bool = False,
    timing: bool = False,
    solver_options: Mapping[str, Any] | None = None,
    evidence: Mapping[Any, Any] | None = None,
    write_lp_file: str | None = None,
    c5_user_cuts: bool = False,
    c5_cut_tol: float = 1e-6,
    c5_max_cuts_per_node: int = 100,
    num_solutions: int = 1,
    topas_method: str = "balas",
) -> RawMapResults:
    """Solve a model of the ``"pyomo"`` or ``"pyomo_strictly_feasible"`` representation (unfinished results).

    The solutions leave out the evidence variables (``evidence``, fixed in
    the model) unless ``solution_with_evidence=True``.  A model built with
    ``omit_c5=True`` gets the c5 constraints as lazy cuts in a Gurobi
    callback (``solver="gurobi"`` only; ``c5_user_cuts`` adds them as user
    cuts too).  An infeasible model has no solution and the termination
    condition of :func:`infeasible_condition`; a solver limit or failure has
    none either, with the solver's termination in the message
    (:func:`termination_of`).
    """
    solver = mip_solver(solver)
    check_num_solutions(solver, num_solutions)
    if timing:  # pragma:nocover
        timer = TicTocTimer()
        timer.tic("optimize_map_query_model - START")

    cut_stats = None
    if model.has_omitted_c5 and solver != "gurobi":
        raise NotImplementedError(
            f"The c5 constraints were omitted, but cut generation is not supported for solver={solver}."
        )

    if solver == "or_topas":
        #
        # AOS solver in or_topas
        #
        if timing:  # pragma:nocover
            timer.toc("Initialize solver")

        aos_solutions, solve_time, tc, message = solve_with_or_topas(
            model,
            solver_options,
            tee=tee,
            num_solutions=num_solutions,
            topas_method=topas_method,
        )
        tc = infeasible_condition(model, tc)

        if timing:  # pragma:nocover
            timer.toc("Completed optimization")

        solutions = [
            parse_aos_solution_pyomo_map_query(model, aos_solution)
            for aos_solution in aos_solutions
        ]

    elif solver == "gurobi":
        #
        # Gurobi ILP solver
        #
        if write_lp_file:
            model.write(write_lp_file)

        conin_sets: dict[str, Any] = {}
        if model.has_omitted_c5:
            conin_sets["LazyConstraints"] = 1
            if c5_user_cuts:
                conin_sets["PreCrush"] = 1
        check_solver_options(solver, solver_options, conin_sets)
        opt = pe.SolverFactory("gurobi_persistent")
        opt.set_instance(model)
        if solver_options:
            for key, val in solver_options.items():
                opt.set_gurobi_param(key, val)

        cut_generator = None
        if model.has_omitted_c5:
            cut_generator = C5LazyCutGenerator(
                model,
                user_cuts=c5_user_cuts,
                tol=c5_cut_tol,
                max_cuts_per_node=c5_max_cuts_per_node,
            )
            opt.set_gurobi_param("LazyConstraints", 1)
            if c5_user_cuts:
                # Allow cuts on the original model to be translated into the
                # presolved model
                opt.set_gurobi_param("PreCrush", 1)
            opt.set_callback(cut_generator)

        if timing:  # pragma:nocover
            timer.toc("Initialize solver")

        solver_timer = TicTocTimer()
        solver_timer.tic(None)
        res = opt.solve(tee=tee, save_results=False)
        solve_time = solver_timer.toc(None)
        tc, message = termination_of(res)
        tc = infeasible_condition(model, tc)

        if timing:  # pragma:nocover
            timer.toc("Completed optimization")

        if tc != TerminationCondition.optimal:
            return RawMapResults.none(
                solve_time, tc, message, results_class=IntegerProgramResults
            )
        solutions = [parse_model_solution_pyomo_map_query(model)]
        if cut_generator is not None:
            cut_stats = CutStats(
                num_lazy_cuts=cut_generator.num_lazy_cuts,
                num_user_cuts=cut_generator.num_user_cuts,
            )

    else:
        #
        # Other ILP solver
        #
        if write_lp_file:
            model.write(write_lp_file)

        opt = pe.SolverFactory(solver)
        if solver_options:
            opt.options = solver_options

        if timing:  # pragma:nocover
            timer.toc("Initialize solver")

        solver_timer = TicTocTimer()
        solver_timer.tic(None)
        res, tc, message = solve_model(opt, model, tee=tee)
        tc = infeasible_condition(model, tc)
        solve_time = solver_timer.toc(None)

        if timing:  # pragma:nocover
            timer.toc("Completed optimization")

        if tc != TerminationCondition.optimal:
            return RawMapResults.none(
                solve_time, tc, message, results_class=IntegerProgramResults
            )
        solutions = [parse_model_solution_pyomo_map_query(model)]

    #
    # Post-optimization processing
    #
    if evidence and not solution_with_evidence:
        for soln in solutions:
            soln.states = {k: v for k, v in soln.states.items() if k not in evidence}

    if timing:  # pragma:nocover
        timer.toc("optimize_map_query_model - STOP")

    if cut_stats is not None:
        if timing:  # pragma:nocover
            timer.toc(f"cut statistics: {cut_stats}")

    return RawMapResults(
        solutions=solutions,
        solve_time=solve_time,
        termination_condition=tc,
        termination_message=message,
        num_requested=requested_solutions(solver, num_solutions, tc),
        results_class=IntegerProgramResults,
        fields=dict(cut_stats=cut_stats),
    )


def parse_model_solution_pyomo_map_query(model: Any) -> RawSolution:
    """Return the solution of a solved MAP query model, including the evidence.

    Every node gets the state whose indicator ``model.V(node, state)`` is 1,
    also when the indicator is fixed (by the evidence or by a pyomo
    constraint).
    """
    var = {r: s.value for r, s in model.V if pe.value(model.V(r, s)) > 0.5}
    assert set(var) == {r for r, _ in model.V}, "Some variables do not have values."
    return RawSolution(states=var, solver_objective=pe.value(model.o))


def parse_aos_solution_pyomo_map_query(model: Any, aos_solution: Any) -> RawSolution:
    """Return the solution of an or_topas solution of a MAP query model.

    As :func:`parse_model_solution_pyomo_map_query`, it includes the evidence.
    """
    # r and s are parameters, not variables, so they are the same in the
    # or_topas solution as in the model.
    var = {
        r: s.value
        for r, s in model.V
        if aos_solution.variable(model.V(r, s).name).value > 0.5
    }
    assert set(var) == {r for r, _ in model.V}, "Some variables do not have values."

    obj_list = aos_solution._objectives
    assert len(obj_list) > 0, "Solution in parse_aos_solution has empty objective list"
    return RawSolution(states=var, solver_objective=obj_list[0].value)

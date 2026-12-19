"""Generic solve and solution parsing for the Pyomo MAP query models.

The models are built by the ``"pyomo"`` and ``"pyomo_strictly_feasible"``
representations (:mod:`conin.representations.pyomo`); this module only solves them.
"""

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, cast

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
    finish,
)
from conin.representations.methods import reject_options_not_taken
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


def solve_with_or_topas(
    model: Any, solver_options: Mapping[str, Any] | None, *, tee: bool = False
) -> tuple[list[Any], float, TerminationCondition, str | None]:
    """Enumerate solutions of the Pyomo ``model`` with or_topas.

    ``solver_options`` are the or_topas options, plus ``topas_method``:
    ``"balas"`` (the default, ``or_topas.aos.enumerate_binary_solutions``) or
    ``"gurobi_solution_pool"`` (``or_topas.aos.gurobi_generate_solutions``).
    The caller's dict is not changed.

    Returns
    -------
    tuple
        ``(solutions, solve_time, termination_condition, message)``: the
        or_topas solutions and the time spent in or_topas.  The condition is
        ``infeasible_or_zero_probability`` if or_topas finds no solution,
        ``insufficient_solutions`` if it finds fewer than the
        ``num_solutions`` given in ``solver_options``, ``solver_error`` if
        its first solve is not optimal for another reason, else
        ``optimal``.

    Raises
    ------
    ImportError
        If or_topas is not installed.
    InvalidInputError
        For an unknown ``topas_method``.
    """
    if not or_topas_available:
        raise ImportError("solver='or_topas' needs or_topas, which is not installed")
    # Copy, so that popping topas_method leaves the caller's dict unchanged.
    solver_options = dict(solver_options or {})
    topas_method = solver_options.pop("topas_method", "balas")
    if topas_method == "balas":
        generate = aos.enumerate_binary_solutions
    elif topas_method == "gurobi_solution_pool":
        generate = aos.gurobi_generate_solutions
    else:
        raise InvalidInputError(f"Asked for {topas_method=}, which is not supported")

    solver_timer = TicTocTimer()
    solver_timer.tic(None)
    try:
        aos_pm = generate(model, tee=tee, **solver_options)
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
    asked = solver_options.get("num_solutions")
    if asked is not None and len(solutions) < asked:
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
    solver: str | None,
    solver_options: Mapping[str, Any] | None,
    tc: TerminationCondition,
) -> int | None:
    """The ``num_requested`` of the results: or_topas's ``num_solutions``.

    ``None`` (the default of ``MapQueryResults.of``) for the other solvers, for
    results without solutions, and when ``num_solutions`` was not given.
    """
    if solver != "or_topas" or tc not in (
        TerminationCondition.optimal,
        TerminationCondition.insufficient_solutions,
    ):
        return None
    return (solver_options or {}).get("num_solutions")


def _solve_pyomo(
    repn: PyomoFactorRepresentation | PyomoStrictlyFeasibleFactorRepresentation,
    q: munch.Munch,
) -> RawMapResults:
    """Solve a MAP query on a ``"pyomo"`` or ``"pyomo_strictly_feasible"`` representation of an MN, BN or DBN.

    ``q`` is the query of :func:`~conin.algorithms.inference.map_query` (``variables``,
    ``evidence``, ``timing`` and ``options``).  The options are
    ``use_cut_generation`` (omit the c5 constraints and generate them as cuts
    with gurobi) and the options of :func:`solve_pyomo_map_query_model`.
    An HMM is solved as its unrolled DBN
    (:func:`~conin.algorithms.inference.hmm_results.solve_unrolled_hmm`).  The solutions
    are not scored here (``log_potential`` is ``None``): ``map_query`` scores
    them.
    """
    options = dict(q.options)
    use_cut_generation = options.pop("use_cut_generation", False)
    reject_options_not_taken(
        solve_pyomo_map_query_model,
        options,
        "map_query(method='integer_program')",
        passed=("timing", "evidence"),
    )
    reject_partial_query(q.variables, repn.nodes)
    model = repn.create_model(
        evidence=q.evidence,
        omit_c5=use_cut_generation,
        timing=q.timing,
    )
    return _solve_ip_model(model, timing=q.timing, evidence=q.evidence, **options)


def solve_pyomo_map_query_model(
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
) -> IntegerProgramResults:
    """Solve a MAP query model.

    The solutions leave out the evidence variables (``evidence``, fixed in the
    model) unless ``solution_with_evidence=True``.

    If the model was created with ``use_cut_generation=True`` and ``solver="gurobi"``,
    then the c5 constraints are generated as lazy constraints in a Gurobi
    callback (and optionally as user cuts if ``c5_user_cuts=True``).  For
    other solvers, the c5 constraints are added to the model before solving.

    If the solver proves the model infeasible (the evidence or the
    constraints exclude every assignment, or leave only zero-probability
    rows of the factors), the result has no solution and the termination
    condition ``infeasible_or_zero_probability``.  A model of the
    ``"pyomo_strictly_feasible"`` representation keeps the zero-probability
    rows, so it is infeasible only if the evidence or the constraints
    exclude every assignment: the termination condition is then
    ``infeasible`` (:func:`infeasible_condition`).  A solver limit or failure
    gives no solution either, with ``status`` ``"aborted"`` or ``"error"``
    and the solver's termination in ``termination_message``
    (:func:`termination_of`).
    """
    # _solve_ip_model makes its results_class IntegerProgramResults.
    return cast(
        IntegerProgramResults,
        finish(
            _solve_ip_model(
                model,
                solver=solver,
                tee=tee,
                solution_with_evidence=solution_with_evidence,
                timing=timing,
                solver_options=solver_options,
                evidence=evidence,
                write_lp_file=write_lp_file,
                c5_user_cuts=c5_user_cuts,
                c5_cut_tol=c5_cut_tol,
                c5_max_cuts_per_node=c5_max_cuts_per_node,
            )
        ),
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
) -> RawMapResults:
    """:func:`solve_pyomo_map_query_model`, unfinished."""
    solver = mip_solver(solver)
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
            model, solver_options, tee=tee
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
        num_requested=requested_solutions(solver, solver_options, tc),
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

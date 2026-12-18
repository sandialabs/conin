"""The MAP result shape (conin.algorithms.inference.results) is the same for every method.

Every method returns a ``MapQueryResults`` (``solution``, ``solutions``,
``status``, ``termination_condition``, ``termination_message``,
``solve_time``, ...) of ``MapSolution`` objects (``states``,
``log_potential``, ``solver_objective``, ...).  ``log_potential`` is the score of the assignment with
the evidence (:func:`conin.algorithms.scoring.log_potential` on the model without its
constraints), so every method gives the same value for the same assignment.
Before, the HMM methods returned ``log_likelihood``, the integer program
``log_factor_sum`` (its objective: -10.21 instead of -3.97 for the same HMM
path) and toulbar2 ``primal_bound``.
"""

import dataclasses
import math

import pytest

import conin.examples.bayesian_network as bex
import conin.examples.dynamic_bayesian_network as dex
import conin.examples.hidden_markov_model as hex_
import conin.examples.markov_network as mex
from conin.config import default_mip_solver
from conin.graphical_models import DiscreteBayesianNetwork, DiscreteCPD
from conin.algorithms.inference import map_query
from conin.algorithms.inference.oracle import a_star
from conin.algorithms.inference.pyomo import (
    CutStats,
    IntegerProgramResults,
    NetworkFlowSolution,
    ip_inference,
    lp_inference,
)
from conin.algorithms.inference.recursive import recursive_a_star
from conin.algorithms.inference.results import (
    DEFAULT_MESSAGES,
    NO_SOLUTION,
    STATUS_OF,
    SolverStatus,
    TerminationCondition,
    has_no_solution,
    MapQueryResults,
    MapSolution,
    RawMapResults,
    RawSolution,
    finish,
    hmm_scorer,
    model_scorer,
    order_states,
)
from conin.algorithms.inference.unconstrained import viterbi
from conin.algorithms.scoring import log_potential, log_probability
from conin.tests.optional import needs_mip, needs_torch
from conin.util import try_import
from conin.examples.tests.builders import in_family

with try_import() as pytoulbar2_available:
    import pytoulbar2  # noqa: F401

OBSERVED = ["o0", "o0", "o1", "o0", "o0"]

needs_toulbar2 = pytest.mark.skipif(
    not pytoulbar2_available, reason="pytoulbar2 not installed"
)

# (method, options, marks) of the solver methods
SOLVERS = [
    pytest.param("integer_program", dict(solver=default_mip_solver), marks=needs_mip),
    pytest.param("toulbar2", {}, marks=needs_toulbar2),
    pytest.param("variable_elimination", {}),
]


def _check_shape(results, solution_class=MapSolution):
    """``results`` are MapQueryResults of ``solution_class``.

    The integer program on an MN, BN or DBN returns its subclass
    (IntegerProgramResults, with ``cut_stats``).
    """
    expected = (
        IntegerProgramResults
        if getattr(results, "cut_stats", "absent") is None
        else MapQueryResults
    )
    assert type(results) is expected
    assert results.solution is results.solutions[0]
    assert isinstance(results.solve_time, float) and results.solve_time >= 0
    for soln in results.solutions:
        assert type(soln) is solution_class


# ---------------------------------------------------------------------
# HMMs: every method, the same shape and the same log_potential
# ---------------------------------------------------------------------

HMM_METHODS = [
    pytest.param("viterbi", {}, None, id="viterbi"),
    pytest.param("a_star", {}, None, id="a_star"),
    pytest.param(
        "integer_program",
        dict(solver=default_mip_solver),
        "float",
        marks=needs_mip,
        id="integer_program",
    ),
    pytest.param(
        "integer_program",
        dict(solver=default_mip_solver, ip_formulation="network_flow"),
        "float",
        marks=needs_mip,
        id="network_flow",
    ),
    pytest.param("toulbar2", {}, "float", marks=needs_toulbar2, id="toulbar2"),
    pytest.param("variable_elimination", {}, None, id="variable_elimination"),
]


@pytest.mark.parametrize("method,options,objective", HMM_METHODS)
@pytest.mark.parametrize("dict_evidence", [False, True])
def test_hmm_results_have_the_same_shape_and_score(
    method, options, objective, dict_evidence
):
    hmm = hex_.sticky_hmm()
    evidence = dict(enumerate(OBSERVED)) if dict_evidence else OBSERVED
    results = map_query(hmm, method=method, evidence=evidence, **options)
    # (The network-flow integer program adds "variables" only with
    # constraints, where it solves the IP instead of the LP.)
    _check_shape(results)
    assert results.termination_condition == "optimal"
    soln = results.solution
    expected = ["h0"] * 5
    assert soln.states == (dict(enumerate(expected)) if dict_evidence else expected)
    # log P(hidden, observed), whatever the method
    assert soln.log_potential == pytest.approx(
        log_probability(hmm, expected, observed=OBSERVED)
    )
    assert soln.log_potential == pytest.approx(-3.968405374586326)
    if objective is None:
        assert soln.solver_objective is None
    else:
        assert isinstance(soln.solver_objective, float)
    assert not hasattr(soln, "hidden") and not hasattr(soln, "log_likelihood")


@needs_mip
def test_hmm_integer_program_score_is_not_its_objective():
    # The integer program's objective normalises each factor of the unrolled
    # DBN, so it is not log P(hidden, observed).
    results = map_query(
        hex_.sticky_hmm(),
        method="integer_program",
        evidence=OBSERVED,
        solver=default_mip_solver,
    )
    assert results.solution.log_potential == pytest.approx(-3.968405374586326)
    assert results.solution.solver_objective == pytest.approx(-10.206729999625834)


@pytest.mark.parametrize(
    "method,options",
    [
        pytest.param(
            "integer_program", dict(solver=default_mip_solver), marks=needs_mip
        ),
        pytest.param("toulbar2", {}, marks=needs_toulbar2),
    ],
)
def test_hmm_score_covers_start_stop(method, options):
    # The solution covers start..stop; it is scored over 0..stop.
    hmm = hex_.sticky_hmm()
    results = map_query(hmm, method=method, evidence=OBSERVED, stop=2, **options)
    assert results.solution.states == ["h0"] * 3
    assert results.solution.log_potential == pytest.approx(
        log_probability(hmm, ["h0"] * 3, observed=OBSERVED[:3])
    )


def test_constrained_hmm_score_is_not_renormalised():
    # Recursive and oracle A* on equivalent constraints: the same path and
    # the same unconstrained score log P(hidden, observed).
    observed = ["o0"] * 15
    rec = map_query(
        in_family(hex_.sticky_h0_count_hmm(), "recursive"),
        method="a_star",
        evidence=observed,
    )
    ora = map_query(
        in_family(hex_.sticky_h0_count_hmm(), "oracle"),
        method="a_star",
        evidence=observed,
    )
    _check_shape(rec)
    _check_shape(ora)
    path = ["h1"] * 3 + ["h0"] * 12
    assert rec.solution.states == ora.solution.states == path
    hmm = hex_.sticky_hmm()
    assert rec.solution.log_potential == pytest.approx(
        log_potential(hmm, path, observed=observed)
    )
    assert ora.solution.log_potential == pytest.approx(rec.solution.log_potential)


@needs_mip
def test_constrained_hmm_integer_program_and_network_flow_agree():
    observed = ["o0"] * 15
    cmodel = hex_.sticky_h0_count_hmm(family="pyomo")
    ip = map_query(
        cmodel, method="integer_program", evidence=observed, solver=default_mip_solver
    )
    nf = map_query(
        cmodel,
        method="integer_program",
        ip_formulation="network_flow",
        evidence=observed,
        solver=default_mip_solver,
    )
    assert ip.solution.states == nf.solution.states
    assert ip.solution.log_potential == pytest.approx(nf.solution.log_potential)
    assert ip.solution.log_potential == pytest.approx(
        log_potential(cmodel.model, ip.solution.states, observed=observed)
    )


def test_a_star_k_best_scores_are_sorted():
    results = map_query(
        hex_.sticky_hmm(), method="a_star", evidence=OBSERVED, num_solutions=4
    )
    _check_shape(results)
    scores = [s.log_potential for s in results.solutions]
    assert scores == sorted(scores, reverse=True)
    hmm = hex_.sticky_hmm()
    for s in results.solutions:
        assert s.log_potential == pytest.approx(
            log_probability(hmm, s.states, observed=OBSERVED)
        )


def test_no_solution_has_the_same_shape():
    results = map_query(
        in_family(hex_.sticky_h0_count_hmm(), "recursive"),
        method="a_star",
        evidence=["o0"] * 5,
    )
    assert isinstance(results, MapQueryResults)
    assert results.solution is None and results.solutions == ()


# ---------------------------------------------------------------------
# A query without a solution has the same result for every method
# ---------------------------------------------------------------------
#
# The evidence or the constraints exclude every assignment.  Before, Viterbi
# and variable elimination returned an arbitrary assignment with
# termination_condition "ok", toulbar2 raised TypeError (or RuntimeError),
# the integer program RuntimeError, network flow and the MVR Viterbi
# InvalidInputError; only A* returned the no-solution result.


def _impossible_hmm():
    # "x" only emits "a" and "y" only "b", and the chain never leaves "x"
    from conin.graphical_models import HiddenMarkovModel

    return HiddenMarkovModel(
        start_probs={"x": 1.0, "y": 0.0},
        transition_probs={
            ("x", "x"): 1.0,
            ("x", "y"): 0.0,
            ("y", "x"): 0.0,
            ("y", "y"): 1.0,
        },
        emission_probs={
            ("x", "a"): 1.0,
            ("x", "b"): 0.0,
            ("y", "a"): 0.0,
            ("y", "b"): 1.0,
        },
    )


def _available(solver):
    import pyomo.environ as pe

    try:
        return bool(pe.SolverFactory(solver).available(exception_flag=False))
    except Exception:
        return False


# Each Pyomo solver interface reports infeasibility differently ("highs" and
# "appsi_highs" raised while loading the missing solution).
IP_SOLVERS = [
    pytest.param(
        solver,
        marks=pytest.mark.skipif(not _available(solver), reason=f"no {solver}"),
        id=solver,
    )
    for solver in ("glpk", "highs", "appsi_highs")
]

# (method, options) of every method for an HMM
HMM_NO_SOLUTION_METHODS = [
    pytest.param("viterbi", {}, id="viterbi"),
    pytest.param("a_star", {}, id="a_star"),
    pytest.param("toulbar2", {}, marks=needs_toulbar2, id="toulbar2"),
    pytest.param("variable_elimination", {}, id="variable_elimination"),
    pytest.param("mvr_viterbi", {}, marks=needs_torch, id="mvr_viterbi"),
]


def _check_no_solution(results, condition=None):
    assert isinstance(results, MapQueryResults)
    assert results.solution is None and results.solutions == ()
    assert has_no_solution(results)
    if condition is not None:
        if not type(condition) is list:
            condition = [condition]
        assert results.termination_condition in condition
    assert results.status == "ok"
    assert results.termination_message
    assert isinstance(results.solve_time, float) and results.solve_time >= 0


@pytest.mark.parametrize(
    "evidence", [["a", "b"], {0: "a", 1: "b"}], ids=["list", "dict"]
)
@pytest.mark.parametrize("method,options", HMM_NO_SOLUTION_METHODS)
def test_hmm_with_impossible_observations_has_no_solution(method, options, evidence):
    _check_no_solution(
        map_query(_impossible_hmm(), method=method, evidence=evidence, **options),
        [TerminationCondition.zero_probability, TerminationCondition.infeasible_or_zero_probability],
    )


@pytest.mark.parametrize("ip_formulation", ["markov_network", "network_flow"])
@pytest.mark.parametrize("solver", IP_SOLVERS)
def test_hmm_integer_program_with_impossible_observations_has_no_solution(
    solver, ip_formulation
):
    results = map_query(
        _impossible_hmm(),
        method="integer_program",
        ip_formulation=ip_formulation,
        evidence=["a", "b"],
        solver=solver,
    )
    _check_no_solution(results, [TerminationCondition.zero_probability, TerminationCondition.infeasible_or_zero_probability])


def _hmm_never_x_at_time_1():
    from conin.constrained_models import ConstrainedGraphicalModel
    from conin.constraints import smoek_constraint_fn

    @smoek_constraint_fn()
    def never_x_at_time_1(model, data):
        return [model.V("H", 1, "x") == 0]

    return ConstrainedGraphicalModel(_impossible_hmm(), never_x_at_time_1)


@pytest.mark.parametrize("ip_formulation", ["markov_network", "network_flow"])
@pytest.mark.parametrize("solver", IP_SOLVERS)
def test_hmm_integer_program_with_infeasible_constraints_has_no_solution(
    solver, ip_formulation
):
    # The observations "a", "a" need "x" at time 1, which the constraint forbids
    cmodel = _hmm_never_x_at_time_1()

    results = map_query(
        cmodel,
        method="integer_program",
        ip_formulation=ip_formulation,
        evidence=["a", "a"],
        solver=solver,
    )
    _check_no_solution(results, [TerminationCondition.zero_probability, TerminationCondition.infeasible_or_zero_probability])
    # Without the constraint the same query has a solution
    results = map_query(
        cmodel.model,
        method="integer_program",
        ip_formulation=ip_formulation,
        evidence=["a", "a"],
        solver=solver,
    )
    _check_shape(results)
    assert results.solution.states == ["x", "x"]


@needs_toulbar2
def test_hmm_toulbar2_with_infeasible_constraints_has_no_solution():
    _check_no_solution(
        map_query(_hmm_never_x_at_time_1(), method="toulbar2", evidence=["a", "a"]),
        [TerminationCondition.infeasible, TerminationCondition.infeasible_or_zero_probability],
    )


@pytest.mark.parametrize(
    "method,options",
    HMM_NO_SOLUTION_METHODS
    + [
        pytest.param(
            "integer_program",
            dict(solver=default_mip_solver, ip_formulation=formulation),
            marks=needs_mip,
            id=formulation,
        )
        for formulation in ("markov_network", "network_flow")
    ],
)
def test_hmm_with_possible_observations_is_unchanged(method, options):
    results = map_query(
        _impossible_hmm(), method=method, evidence=["a", "a"], **options
    )
    assert results.solution.states == ["x", "x"]
    assert results.termination_condition == "optimal"


def _abc_constrained(constraint):
    from conin.constrained_models import ConstrainedGraphicalModel

    return ConstrainedGraphicalModel(mex.abc_mn(), constraint)


def _static_no_solution_cases():
    from conin.constraints import smoek_constraint_fn, toulbar2_constraint_fn

    @smoek_constraint_fn()
    def a_and_b_equal_and_different(model):
        return [model.V("A", s) == model.V("B", s) for s in [0, 1, 2]] + [
            model.V("A", s) + model.V("B", s) <= 1 for s in [0, 1, 2]
        ]

    @smoek_constraint_fn()
    def a_and_b_are_0(model):
        return [model.V("A", 0) + model.V("B", 0) == 2]

    @toulbar2_constraint_fn()
    def a_is_not_1(model):
        model.AddFunction([model.V["A"]], [0, model.Top, 0])

    infeasible = _abc_constrained(a_and_b_equal_and_different)
    # B = 1 has probability zero.  toulbar2 encodes a zero probability as a
    # large finite cost, so it found an assignment of probability zero.
    zero_probability = DiscreteBayesianNetwork(
        states={"A": [0, 1], "B": [0, 1]},
        cpds=[
            DiscreteCPD(node="A", values=[0.4, 0.6]),
            DiscreteCPD(node="B", parents=["A"], values={0: [1.0, 0.0], 1: [1.0, 0.0]}),
        ],
    )
    for method, options, marks in [
        ("integer_program", dict(solver=default_mip_solver), needs_mip),
        ("toulbar2", {}, needs_toulbar2),
        ("variable_elimination", {}, ()),
    ]:
        yield pytest.param(
            infeasible, method, options, None, marks=marks, id=f"infeasible-{method}"
        )
        yield pytest.param(
            _abc_constrained(a_and_b_are_0),
            method,
            options,
            {"A": 1},
            marks=marks,
            id=f"constraint_vs_evidence-{method}",
        )
        yield pytest.param(
            zero_probability,
            method,
            options,
            {"B": 1},
            marks=marks,
            id=f"zero_probability_evidence-{method}",
        )
    # toulbar2 finds these contradictions while it adds the constraint
    yield pytest.param(
        _abc_constrained(a_is_not_1),
        "toulbar2",
        {},
        {"A": 1},
        marks=needs_toulbar2,
        id="toulbar2_constraint_vs_evidence-toulbar2",
    )


@pytest.mark.parametrize(
    "model,method,options,evidence", list(_static_no_solution_cases())
)
def test_static_model_without_a_solution_has_no_solution(
    model, method, options, evidence
):
    _check_no_solution(
        map_query(model, method=method, evidence=evidence, **options),
        [TerminationCondition.zero_probability, TerminationCondition.infeasible_or_zero_probability],
    )


def test_partial_variable_elimination_without_a_solution_has_no_solution():
    from conin.constraints import smoek_constraint_fn

    @smoek_constraint_fn()
    def a_and_b_are_0(model):
        return [model.V("A", 0) + model.V("B", 0) == 2]

    model = _abc_constrained(a_and_b_are_0)
    _check_no_solution(
        map_query(
            model, method="variable_elimination", variables=["C"], evidence={"A": 1}
        ),
        [TerminationCondition.zero_probability, TerminationCondition.infeasible_or_zero_probability],
    )
    results = map_query(model, method="variable_elimination", variables=["C"])
    assert set(results.solution.states) == {"C"}


def test_hmm_functions_without_a_solution_have_no_solution():
    hmm = _impossible_hmm()
    _check_no_solution(
        viterbi(observed=["a", "b"], hmm=hmm),
        TerminationCondition.zero_probability,
    )
    _check_no_solution(
        a_star(observed=["a", "b"], hmm=hmm),
        TerminationCondition.zero_probability,
    )
    _check_no_solution(
        recursive_a_star(hmm=hmm, observed=["a", "b"]),
        [TerminationCondition.zero_probability, TerminationCondition.infeasible_or_zero_probability],
    )


@pytest.mark.parametrize("solver", IP_SOLVERS)
def test_network_flow_functions_without_a_solution_have_no_solution(solver):
    _check_no_solution(
        lp_inference(hmm=_impossible_hmm(), observed=["a", "b"], solver=solver),
        TerminationCondition.zero_probability,
    )
    _check_no_solution(
        ip_inference(hmm=_hmm_never_x_at_time_1(), observed=["a", "a"], solver=solver),
        [TerminationCondition.zero_probability, TerminationCondition.infeasible_or_zero_probability],
    )


def test_no_solution_errors_are_invalid_input_errors():
    # Code that called the representations or the MVR Viterbi directly and
    # caught InvalidInputError still does.
    from conin.exceptions import InfeasibleQueryError, InvalidInputError

    assert issubclass(InfeasibleQueryError, InvalidInputError)


def test_termination_of_pyomo_results():
    # Only a proof of infeasibility means "no solution"; a limit is
    # "aborted" and any other solver failure "error", with the details.
    from pyomo.opt import SolverResults, SolverStatus, TerminationCondition as PTC

    from conin.algorithms.inference.pyomo.solve import termination_of

    def results(status, condition, message=None):
        res = SolverResults()
        res.solver.status = status
        res.solver.termination_condition = condition
        if message:
            res.solver.message = message
        return res

    no_solution = TerminationCondition.infeasible_or_zero_probability
    assert termination_of(results(SolverStatus.warning, PTC.infeasible)) == (
        no_solution,
        None,
    )
    assert termination_of(results(SolverStatus.warning, PTC.infeasibleOrUnbounded)) == (
        no_solution,
        None,
    )
    assert termination_of(results(SolverStatus.ok, PTC.optimal)) == (
        TerminationCondition.optimal,
        None,
    )
    tc, message = termination_of(results(SolverStatus.aborted, PTC.maxTimeLimit))
    assert tc == TerminationCondition.max_time
    assert "maxTimeLimit" in message
    tc, message = termination_of(results(SolverStatus.error, PTC.error, "boom"))
    assert tc == TerminationCondition.solver_error
    assert STATUS_OF[tc] == "error"
    assert "boom" in message and "error" in message


# ---------------------------------------------------------------------
# The HMM functions called directly have the same shape
# ---------------------------------------------------------------------


def test_hmm_functions_have_the_same_shape():
    hmm = hex_.sticky_hmm()
    expected = log_probability(hmm, ["h0"] * 5, observed=OBSERVED)
    for results in [
        viterbi(observed=OBSERVED, hmm=hmm),
        a_star(observed=OBSERVED, hmm=hmm),
        recursive_a_star(hmm=hmm, observed=OBSERVED),
    ]:
        _check_shape(results)
        assert results.solution.states == ["h0"] * 5
        assert results.solution.log_potential == pytest.approx(expected)


@needs_mip
def test_network_flow_functions_have_the_same_shape():
    hmm = hex_.sticky_hmm()
    expected = log_probability(hmm, ["h0"] * 5, observed=OBSERVED)
    lp = lp_inference(hmm=hmm, observed=OBSERVED, solver=default_mip_solver)
    _check_shape(lp)
    ip = ip_inference(
        hmm=hex_.sticky_h0_count_hmm(family="pyomo"),
        observed=["o0"] * 15,
        solver=default_mip_solver,
    )
    _check_shape(ip, NetworkFlowSolution)
    assert lp.solution.log_potential == pytest.approx(expected)
    # Without constraints the LP objective is log P(hidden, observed).
    assert lp.solution.solver_objective == pytest.approx(expected)


# ---------------------------------------------------------------------
# MN, BN and DBN: the solver methods agree on log_potential
# ---------------------------------------------------------------------


def _static_cases():
    return {
        "mn": (mex.abc_mn(), {}),
        "mn_evidence": (mex.abc_mn(), dict(evidence={"A": 0})),
        "bn": (bex.cancer_bn(), {}),
        "bn_evidence": (bex.cancer_bn(), dict(evidence={"Cancer": 1})),
        "dbn": (dex.simple1_dbn(), dict(stop=2)),
    }


@pytest.mark.parametrize("method,options", SOLVERS)
@pytest.mark.parametrize("case", list(_static_cases()))
def test_static_results_are_scored_with_the_evidence(method, options, case):
    pgm, kwds = _static_cases()[case]
    if method == "variable_elimination" and case == "dbn":
        pytest.skip("covered by the HMM case (VE on DBNs is slow here)")
    results = map_query(pgm, method=method, **kwds, **options)
    _check_shape(results)
    soln = results.solution
    # log_potential is the score of the assignment with the evidence; for a
    # Markov network the sum of the log factors.
    assignment = dict(kwds.get("evidence", {}))
    assignment.update(soln.states)
    if case == "dbn":
        unrolled = {k: v for k, v in assignment.items() if k[1] <= 2}
        assert soln.log_potential == pytest.approx(log_potential(pgm, unrolled))
    else:
        assert soln.log_potential == pytest.approx(log_potential(pgm, assignment))
    if method == "variable_elimination":
        assert soln.solver_objective is None
    else:
        assert isinstance(soln.solver_objective, float)


@needs_mip
@pytest.mark.parametrize("case", list(_static_cases()))
def test_solver_methods_agree_on_log_potential(case):
    pgm, kwds = _static_cases()[case]
    scores = {}
    if default_mip_solver is not None:
        scores["ip"] = map_query(
            pgm, method="integer_program", solver=default_mip_solver, **kwds
        ).solution.log_potential
    if pytoulbar2_available:
        scores["tb2"] = map_query(pgm, method="toulbar2", **kwds).solution.log_potential
    if len(scores) < 2:
        pytest.skip("needs pytoulbar2")
    assert scores["ip"] == pytest.approx(scores["tb2"])


@pytest.mark.parametrize("method,options", SOLVERS)
def test_constrained_static_score_is_not_renormalised(method, options):
    # A constrained BN: log_potential is the unconstrained log P(x) of the
    # (feasible) MAP assignment, the same as log_potential of the
    # constrained model (which is -inf only for an infeasible assignment).
    if method == "variable_elimination":
        example = in_family(bex.cancer_dyspnoea_xray_differ_bn(), "factor_oracle")
    elif method == "toulbar2":
        example = bex.cancer_dyspnoea_xray_differ_bn(family="toulbar2")
    else:
        example = bex.cancer_dyspnoea_xray_differ_bn(family="pyomo")
    cmodel = example
    results = map_query(cmodel, method=method, **options)
    states = results.solution.states
    assert results.solution.log_potential == pytest.approx(
        log_potential(cmodel.model, states)
    )


def test_partial_map_query_has_no_log_potential():
    pgm = bex.cancer_bn()
    results = map_query(pgm, method="variable_elimination", variables=["Cancer"])
    _check_shape(results)
    assert set(results.solution.states) == {"Cancer"}
    assert results.solution.log_potential is None


def test_toulbar2_without_pytoulbar2_raises_import_error(monkeypatch):
    import conin.algorithms.inference.toulbar2.solve as mod

    monkeypatch.setattr(mod, "pytoulbar2_available", False)
    with pytest.raises(ImportError, match="needs pytoulbar2"):
        map_query(mex.abc_mn(), method="toulbar2")


# ---------------------------------------------------------------------
# The helpers
# ---------------------------------------------------------------------


def test_map_query_results_and_map_solution():
    soln = MapSolution(states={"A": 1}, solver_objective=2.0)
    assert soln == MapSolution(
        states={"A": 1}, log_potential=None, solver_objective=2.0
    )
    results = MapQueryResults.of([soln], solve_time=0.5)
    assert results == MapQueryResults(
        solutions=(soln,),
        termination_condition="optimal",
        solve_time=0.5,
    )
    assert results.solution is soln and results.num_requested == 1
    assert results.status == "ok"
    assert results.termination_message == DEFAULT_MESSAGES[TerminationCondition.optimal]
    empty = MapQueryResults.of(
        [], solve_time=0.0, termination_condition="max_time", termination_message="x"
    )
    assert empty.solution is None and empty.solutions == ()
    assert empty.status == SolverStatus.aborted
    assert empty.termination_message == "x"
    with pytest.raises(ValueError):
        MapQueryResults.of([], solve_time=0.0, termination_condition="max_time: 1")


def test_status_follows_the_termination_condition():
    assert set(STATUS_OF) == set(TerminationCondition)
    assert set(DEFAULT_MESSAGES) == set(TerminationCondition)
    assert all(STATUS_OF[tc] == "ok" for tc in NO_SOLUTION)
    # String enums: comparisons with plain strings keep working.
    assert TerminationCondition.infeasible == "infeasible"
    assert SolverStatus.ok == "ok"
    for tc in NO_SOLUTION:
        results = finish(RawMapResults.none(0.0, tc))
        assert has_no_solution(results) and results.has_no_solution
    failed = finish(RawMapResults.none(1.0, "solver_error", "x"))
    assert failed.status == "error" and not failed.has_no_solution
    assert failed.termination_message == "x"


def test_finish_makes_the_results_once():
    raw = RawMapResults(
        solutions=[RawSolution(states={"A": 1}, solver_objective=2.0)],
        solve_time=0.5,
        results_class=IntegerProgramResults,
        fields=dict(cut_stats=CutStats(num_lazy_cuts=1, num_user_cuts=0)),
    )
    results = finish(raw)
    assert type(results) is IntegerProgramResults
    assert results.cut_stats.num_lazy_cuts == 1
    assert results.solution == MapSolution(states={"A": 1}, solver_objective=2.0)
    assert results.solve_time == 0.5 and results.termination_condition == "optimal"
    # The fields of a solution subclass come from RawSolution.fields.
    flow = finish(
        RawMapResults(
            solutions=[RawSolution(states=["h0"], fields=dict(variables={"x": 1.0}))],
            solution_class=NetworkFlowSolution,
        )
    )
    assert type(flow.solution) is NetworkFlowSolution
    assert flow.solution.variables == {"x": 1.0}
    # The layers change the raw results in place before they are finished.
    raw = RawMapResults(solutions=[RawSolution(states=[0, 1])])
    assert raw.map_states(lambda s: [str(h) for h in s.states]) is raw
    assert finish(raw).solution.states == ["0", "1"]


def test_model_scorer_restricts_to_the_nodes_and_adds_the_evidence():
    pgm = mex.abc_mn()
    raw = RawMapResults(
        solutions=[RawSolution(states={"C": 1, "B": 2}), RawSolution(states={"B": 2})],
        num_requested=2,
    )
    results = finish(
        raw, model_scorer(pgm, evidence={"A": 2, "Z": 0}, nodes=("A", "B", "C"))
    )
    assert results.solutions[0].log_potential == pytest.approx(
        log_potential(pgm, {"A": 2, "B": 2, "C": 1})
    )
    assert results.solutions[1].log_potential is None


def test_order_states_puts_the_states_in_node_order():
    raw = RawMapResults(solutions=[RawSolution(states={"Z": 0, "C": 1, "B": 2})])
    assert order_states(raw, ("A", "B", "C")) is raw
    assert list(raw.solutions[0].states) == ["B", "C", "Z"]


def test_finish_drops_solutions_of_probability_zero():
    pgm = DiscreteBayesianNetwork(
        states={"A": [0, 1]}, cpds=[DiscreteCPD(node="A", values=[1.0, 0.0])]
    )
    score = model_scorer(pgm, evidence={}, nodes=("A",))

    def raw(*states, **kwargs):
        return RawMapResults(
            solutions=[RawSolution(states={"A": a}) for a in states],
            solve_time=0.0,
            **kwargs,
        )

    results = finish(raw(1, 0), score)
    assert [s.states for s in results.solutions] == [{"A": 0}]
    assert results.solution is results.solutions[0]
    assert results.termination_condition == "insufficient_solutions"
    assert results.status == "warning"
    assert "1 have probability zero" in results.termination_message

    _check_no_solution(finish(raw(1), score), "zero_probability")

    hmm = _impossible_hmm()
    hmm_raw = RawMapResults(solutions=[RawSolution(states=["x", "x"])], solve_time=0.0)
    _check_no_solution(finish(hmm_raw, hmm_scorer(hmm, ["b", "b"])), "zero_probability")

    # All there is, all of probability zero: no solution.
    results = finish(
        raw(1, termination_condition="insufficient_solutions", num_requested=2), score
    )
    _check_no_solution(results, "zero_probability")

    # A limit is kept: the dropped solutions say nothing about the others.
    results = finish(raw(1, termination_condition="max_time"), score)
    assert results.solutions == () and results.termination_condition == "max_time"

    # A method's own score is kept when finish() is given no scorer.
    own = RawMapResults(
        solutions=[RawSolution(states=[0], log_potential=-math.inf)], solve_time=0.0
    )
    _check_no_solution(finish(own), "zero_probability")


def test_hmm_scorer_sparse_observations():
    # A {time: label} dict: an unobserved time contributes its transition only.
    hmm = hex_.sticky_hmm()
    hidden = ["h0", "h1", "h1"]

    def scored(observed):
        raw = RawMapResults(solutions=[RawSolution(states=list(hidden))])
        return finish(raw, hmm_scorer(hmm, observed))

    sparse = scored({0: "o0", 2: "o1"})
    dense = scored(["o0", "o1", "o1"])
    full = log_probability(hmm, hidden, observed=["o0", "o1", "o1"])
    h1, o1 = (
        hmm.representation("matvec").hidden_to_internal["h1"],
        hmm.representation("matvec").observable_to_internal["o1"],
    )
    emission_at_1 = math.log(hmm.representation("matvec").emission_mat.tolist()[h1][o1])
    assert dense.solution.log_potential == pytest.approx(full)
    assert sparse.solution.log_potential == pytest.approx(full - emission_at_1)


# ---------------------------------------------------------------------
# The order of the states
# ---------------------------------------------------------------------


@pytest.mark.parametrize("method, options", SOLVERS)
def test_states_are_in_the_order_of_the_model_nodes(method, options):
    # The CPDs are given in an order other than the (sorted) nodes.
    bn = DiscreteBayesianNetwork(
        states={"C": [0, 1], "A": [0, 1], "B": [0, 1]},
        cpds=[
            DiscreteCPD(node="C", values=[0.4, 0.6]),
            DiscreteCPD(node="B", parents=["C"], values={0: [0.3, 0.7], 1: [0.8, 0.2]}),
            DiscreteCPD(node="A", parents=["B"], values={0: [0.5, 0.5], 1: [0.1, 0.9]}),
        ],
    )
    results = map_query(bn, method=method, evidence={"B": 1}, **options)
    assert list(results.solution.states) == [n for n in bn.nodes if n != "B"]
    results = map_query(
        bn, method=method, evidence={"B": 1}, solution_with_evidence=True, **options
    )
    assert list(results.solution.states) == list(bn.nodes)


# ---------------------------------------------------------------------
# MapQueryResults: the condition and the solutions must agree
# ---------------------------------------------------------------------


def test_map_query_results_reject_a_condition_their_solutions_contradict():
    one = MapSolution(states={"A": 1})
    for tc in NO_SOLUTION:
        with pytest.raises(ValueError, match="cannot have solutions"):
            MapQueryResults.of([one], solve_time=0.0, termination_condition=tc)
    with pytest.raises(ValueError, match="'optimal' results need the 2"):
        MapQueryResults.of([one], solve_time=0.0, num_requested=2)
    with pytest.raises(ValueError, match="'optimal' results need the 1"):
        MapQueryResults.of([], solve_time=0.0, termination_condition="optimal")
    for solutions in ([], [one, one]):
        with pytest.raises(ValueError, match="between 1 and 1 solutions"):
            MapQueryResults.of(
                solutions,
                solve_time=0.0,
                termination_condition="insufficient_solutions",
                num_requested=2,
            )
    with pytest.raises(ValueError, match="'solver_error' results cannot have"):
        MapQueryResults.of([one], solve_time=0.0, termination_condition="solver_error")
    # A learner's condition is not a MAP query's.
    with pytest.raises(ValueError, match="cannot have termination condition"):
        MapQueryResults.of([one], solve_time=0.0, termination_condition="converged")
    with pytest.raises(TypeError, match="MapSolution"):
        MapQueryResults.of([{"states": {"A": 1}}], solve_time=0.0)
    # A limit may stop a search with or without solutions.
    for solutions in ([], [one]):
        assert MapQueryResults.of(
            solutions, solve_time=0.0, termination_condition="max_time"
        ).status == ("aborted")


def test_map_query_results_are_frozen_and_copies_are_checked_again():
    soln = MapSolution(states={"A": 1})
    results = MapQueryResults.of([soln], solve_time=0.0)
    with pytest.raises(dataclasses.FrozenInstanceError):
        results.solutions = ()
    with pytest.raises(dataclasses.FrozenInstanceError):
        soln.states = {}
    # The status is derived, so it cannot be set to disagree.
    with pytest.raises(AttributeError):
        results.status = "error"
    # There is no replace method: results are made once, by finish().
    assert not hasattr(results, "replace") and not hasattr(soln, "replace")
    # A copy made with dataclasses.replace is checked like new results.
    with pytest.raises(ValueError, match="cannot have solutions"):
        dataclasses.replace(results, termination_condition="infeasible")
    assert results.termination_condition == "optimal"  # unchanged


def test_map_query_results_to_dict():
    soln = MapSolution(states={"A": 1}, log_potential=-1.0)
    results = IntegerProgramResults.of(
        [soln],
        solve_time=0.5,
        cut_stats=CutStats(num_lazy_cuts=2, num_user_cuts=0),
    )
    d = results.to_dict()
    assert d["status"] == "ok" and d["termination_condition"] == "optimal"
    assert d["solutions"] == [
        dict(states={"A": 1}, log_potential=-1.0, solver_objective=None)
    ]
    assert d["cut_stats"] == dict(num_lazy_cuts=2, num_user_cuts=0)
    assert set(d) == {
        "status",
        "termination_condition",
        "termination_message",
        "solve_time",
        "solutions",
        "num_requested",
        "cut_stats",
    }


def test_to_dict_of_real_results_is_json():
    # Experiments write the results with json, next to their own values.
    import json

    results = map_query(hex_.sticky_hmm(), method="viterbi", evidence=OBSERVED)
    d = json.loads(json.dumps({**results.to_dict(), "total_time": 0.25}))
    assert d["solutions"][0]["states"] == ["h0"] * 5
    assert d["status"] == "ok" and d["total_time"] == 0.25


def test_solution_states_are_read_only():
    soln = MapSolution(states={"A": 1})
    with pytest.raises(TypeError, match="read-only"):
        soln.states["A"] = 2
    # A subclass freezes the containers it lists in FROZEN_FIELDS.
    flow = NetworkFlowSolution(states=["h0"], variables={"x": 1.0})
    assert flow.variables == {"x": 1.0}
    with pytest.raises(TypeError, match="read-only"):
        flow.variables["x"] = 0.0
    with pytest.raises(TypeError, match="read-only"):
        flow.states.append("h1")

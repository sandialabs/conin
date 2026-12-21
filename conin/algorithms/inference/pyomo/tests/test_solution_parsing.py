"""Tests for the Pyomo solution parsers.

They are tested without a solver: the variable values of a built model are set
by hand, and the or_topas (aos) solutions are stubbed from the same values.
The or_topas paths are also run end to end with a stubbed ``aos`` module, so
the shape of their results (``states`` on every solution) is checked; the
network-flow parser used to return ``variable_value`` instead of ``states``.
"""

import importlib
import types

import pyomo.environ as pyo
from pyomo.opt import SolverResults, SolverStatus, TerminationCondition as PTC
import pytest

import conin.examples.hidden_markov_model as hex_
import conin.examples.markov_network as mex
from conin.config import default_mip_solver
from conin.constrained_models import ConstrainedGraphicalModel
from conin.constraints.pyomo import PyomoConstraint
from conin.exceptions import InvalidInputError
from conin.algorithms.inference import map_query
from conin.algorithms.inference.pyomo.solve import (
    parse_aos_solution_pyomo_map_query,
    parse_model_solution_pyomo_map_query,
)
from conin.algorithms.inference.pyomo.hmm_network_flow import (
    parse_aos_solution_pyomo_ip_inference,
    parse_model_solution_pyomo_ip_inference,
)
from conin.algorithms.inference.results import RawSolution
from conin.algorithms.scoring import log_potential, log_probability
from conin.algorithms.inference.pyomo import IntegerProgramResults
from conin.tests.optional import needs_mip

solve_module = importlib.import_module("conin.algorithms.inference.pyomo.solve")

# ---------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------


class _AosVar:
    def __init__(self, var):
        self.name = var.name
        self.value = var.value
        self.fixed = var.is_fixed()


class _AosSolution:
    """The parts of an or_topas solution that the parsers read."""

    def __init__(self, model, objective):
        self._variables = [_AosVar(v) for v in model.component_data_objects(pyo.Var)]
        self._by_name = {v.name: v for v in self._variables}
        self._objectives = [types.SimpleNamespace(value=objective)]

    def variable(self, name):
        return self._by_name[name]


def _set_mn_assignment(model, assignment):
    """Set model.q and model.r to the 0/1 values of a total assignment."""
    if hasattr(model, "infinite_loglikelihood"):
        model.infinite_loglikelihood.set_value(0)
    for (r, s), var in model.V.items():
        if not var.is_fixed():
            var.set_value(1 if assignment[r] == s.value else 0)
    for var in model.r.values():
        var.set_value(0)


def _abc_model(evidence=None):
    repn = ConstrainedGraphicalModel(mex.abc_mn()).representation("pyomo")
    return repn.create_model(evidence=evidence)


def _network_flow_model(observed):
    chmm = ConstrainedGraphicalModel(hex_.sticky_hmm())
    repn = chmm.representation("pyomo_network_flow")
    M, data = repn.create_model(observed=observed)
    return repn.hidden_markov_model, M, data


def _set_hidden_path(M, data, hmm, hidden):
    for (t, a), var in M.hmm.x.items():
        var.set_value(1 if hidden[t] == hmm.hidden_states[a] else 0)


# ---------------------------------------------------------------------
# parse_*_solution_pyomo_map_query
# ---------------------------------------------------------------------

abc_mn = {"A": 2, "B": 2, "C": 1}


def test_parse_model_solution_reads_the_assignment():
    model = _abc_model()
    _set_mn_assignment(model, abc_mn)
    soln = parse_model_solution_pyomo_map_query(model)
    assert soln.states == abc_mn
    assert type(soln) is RawSolution
    assert soln.log_potential is None


def test_parse_model_solution_includes_the_evidence():
    # The integer program leaves it out unless solution_with_evidence.
    model = _abc_model(evidence={"B": 2})
    _set_mn_assignment(model, abc_mn)
    soln = parse_model_solution_pyomo_map_query(model)
    assert soln.states == abc_mn


@needs_mip
@pytest.mark.parametrize("with_evidence", [False, True])
def test_map_query_keeps_a_node_fixed_by_a_pyomo_constraint(with_evidence):
    # A node whose indicator a pyomo constraint fixes is not evidence; it was
    # left out of the solution, which then had no log_potential.
    def fix_a(model):
        for (r, s), var in model.V.items():
            if r == "A":
                var.fix(1 if s.value == 0 else 0)

    pgm = mex.abc_mn()
    cmodel = ConstrainedGraphicalModel(pgm, constraints=[PyomoConstraint(fix_a)])
    results = map_query(
        cmodel,
        method="integer_program",
        evidence={"C": 1},
        solution_with_evidence=with_evidence,
        solver=default_mip_solver,
    )
    states = results.solution.states
    assert states["A"] == 0
    assert ("C" in states) == with_evidence
    expected = log_potential(pgm, {**states, "C": 1})
    assert results.solution.log_potential == pytest.approx(expected)


def test_parse_model_solution_missing_value_raises():
    model = _abc_model()
    for var in model.q.values():
        var.set_value(0)
    with pytest.raises(AssertionError, match="do not have values"):
        parse_model_solution_pyomo_map_query(model)


def test_parse_aos_solution_matches_parse_model_solution():
    model = _abc_model(evidence={"B": 2})
    _set_mn_assignment(model, abc_mn)
    expected = parse_model_solution_pyomo_map_query(model)
    aos_solution = _AosSolution(model, objective=expected.solver_objective)
    assert parse_aos_solution_pyomo_map_query(model, aos_solution) == expected


# ---------------------------------------------------------------------
# parse_*_solution_pyomo_ip_inference (network flow)
# ---------------------------------------------------------------------

HIDDEN = ["h0", "h1", "h1"]


def test_parse_network_flow_model_solution():
    hmm, M, data = _network_flow_model(["o0", "o1", "o1"])
    _set_hidden_path(M, data, hmm, HIDDEN)
    for var in M.component_data_objects(pyo.Var):
        if var.value is None:
            var.set_value(0)
    soln = parse_model_solution_pyomo_ip_inference(
        M=M, hmm=hmm, T=3, objective=-1.5, data=data
    )
    assert soln.states == HIDDEN
    assert soln.solver_objective == -1.5
    assert soln.fields["variables"]


def test_parse_network_flow_aos_solution_has_states():
    hmm, M, data = _network_flow_model(["o0", "o1", "o1"])
    _set_hidden_path(M, data, hmm, HIDDEN)
    for var in M.component_data_objects(pyo.Var):
        if var.value is None:
            var.set_value(0)
    soln = parse_aos_solution_pyomo_ip_inference(
        aos_solution=_AosSolution(M, objective=-2.0), M=M, hmm=hmm, T=3, data=data
    )
    assert soln.states == HIDDEN
    assert soln.solver_objective == -2.0
    assert soln.fields["variables"]


def test_parse_network_flow_solution_missing_state_raises():
    hmm, M, data = _network_flow_model(["o0", "o1"])
    for var in M.component_data_objects(pyo.Var):
        var.set_value(0)
    with pytest.raises(AssertionError, match="missing hidden state"):
        parse_model_solution_pyomo_ip_inference(
            M=M, hmm=hmm, T=2, objective=0.0, data=data
        )


# ---------------------------------------------------------------------
# The or_topas paths end to end (aos stubbed)
# ---------------------------------------------------------------------


def _stub_aos(solutions_for):
    """An ``aos`` module whose methods return ``solutions_for(model)``."""

    def run(model, **options):
        return types.SimpleNamespace(solutions=solutions_for(model))

    return types.SimpleNamespace(
        enumerate_binary_solutions=run, gurobi_generate_solutions=run
    )


def _use_aos(monkeypatch, solutions_for):
    # Both or_topas paths call solve_with_or_topas, in the solve module.
    monkeypatch.setattr(solve_module, "or_topas_available", True)
    monkeypatch.setattr(solve_module, "aos", _stub_aos(solutions_for), raising=False)


def _network_flow_solutions(paths):
    """aos solutions of a network-flow model, one per hidden path."""

    def solutions_for(M):
        hmm = hex_.sticky_hmm()
        result = []
        for i, hidden in enumerate(paths):
            for (t, a), var in M.hmm.x.items():
                var.set_value(1 if hidden[t] == hmm.hidden_states[a] else 0)
            for var in M.component_data_objects(pyo.Var):
                if var.value is None:
                    var.set_value(0)
            result.append(_AosSolution(M, objective=-float(i)))
        return result

    return solutions_for


PATHS = [["h0", "h0", "h1"], ["h1", "h1", "h1"]]


def test_network_flow_or_topas_solutions(monkeypatch):
    _use_aos(monkeypatch, _network_flow_solutions(PATHS))
    chmm = hex_.sticky_h0_count_hmm(family="pyomo")
    results = map_query(
        chmm,
        method="integer_program",
        ip_formulation="network_flow",
        evidence=["o0", "o1", "o1"],
        solver="or_topas",
        num_solutions=2,
    )
    assert [s.states for s in results.solutions] == PATHS
    assert results.solution is results.solutions[0]
    assert [s.solver_objective for s in results.solutions] == [0.0, -1.0]
    # log_potential is the score of each path, not the stubbed objective.
    hmm = chmm.model
    observed = ["o0", "o1", "o1"]
    assert [s.log_potential for s in results.solutions] == [
        pytest.approx(log_probability(hmm, p, observed=observed)) for p in PATHS
    ]


def test_map_query_network_flow_or_topas_with_dict_evidence(monkeypatch):
    # key_solutions_by_time reads soln.states, which the or_topas solutions
    # did not have.
    _use_aos(monkeypatch, _network_flow_solutions(PATHS))
    results = map_query(
        hex_.sticky_h0_count_hmm(family="pyomo"),
        method="integer_program",
        ip_formulation="network_flow",
        evidence={0: "o0", 1: "o1", 2: "o1"},
        solver="or_topas",
        num_solutions=2,
    )
    assert [s.states for s in results.solutions] == [dict(enumerate(p)) for p in PATHS]
    assert results.solution.states == {0: "h0", 1: "h0", 2: "h1"}


def test_integer_program_or_topas_solutions(monkeypatch):
    assignments = [abc_mn, {"A": 0, "B": 0, "C": 0}]

    def solutions_for(model):
        result = []
        for i, assignment in enumerate(assignments):
            _set_mn_assignment(model, assignment)
            result.append(_AosSolution(model, objective=-float(i)))
        return result

    _use_aos(monkeypatch, solutions_for)
    results = map_query(
        mex.abc_mn(), method="integer_program", solver="or_topas", num_solutions=2
    )
    assert [s.states for s in results.solutions] == assignments
    assert results.solution is results.solutions[0]
    assert [s.solver_objective for s in results.solutions] == [0.0, -1.0]
    # map_query scores each solution on the model.
    assert [s.log_potential for s in results.solutions] == [
        pytest.approx(log_potential(mex.abc_mn(), a)) for a in assignments
    ]
    assert results.termination_condition == "optimal"


@pytest.mark.parametrize(
    "solve",
    [
        lambda: map_query(mex.abc_mn(), method="integer_program", solver="or_topas"),
        lambda: map_query(
            hex_.sticky_h0_count_hmm(family="pyomo"),
            method="integer_program",
            ip_formulation="network_flow",
            evidence=["o0"],
            solver="or_topas",
        ),
    ],
    ids=["markov_network", "network_flow"],
)
def test_or_topas_without_solutions_has_no_solution(monkeypatch, solve):
    # No solution is a result, as for every other method.
    _use_aos(monkeypatch, lambda model: [])
    results = solve()
    assert results.solutions == () and results.solution is None
    assert results.termination_condition == "infeasible_or_zero_probability"
    assert results.status == "ok"


def test_or_topas_not_installed_raises_import_error(monkeypatch):
    monkeypatch.setattr(solve_module, "or_topas_available", False)
    with pytest.raises(ImportError, match="needs or_topas"):
        map_query(
            hex_.sticky_h0_count_hmm(family="pyomo"),
            method="integer_program",
            ip_formulation="network_flow",
            evidence=["o0"],
            solver="or_topas",
        )


def test_unknown_topas_method_raises(monkeypatch):
    _use_aos(monkeypatch, lambda model: [])
    with pytest.raises(InvalidInputError, match="topas_method='nope'"):
        map_query(
            hex_.sticky_h0_count_hmm(family="pyomo"),
            method="integer_program",
            ip_formulation="network_flow",
            evidence=["o0"],
            solver="or_topas",
            topas_method="nope",
        )


def test_network_flow_lp_finds_one_solution():
    from conin.exceptions import InvalidInputError

    with pytest.raises(InvalidInputError, match="num_solutions must be 1, got 2"):
        map_query(
            hex_.sticky_hmm(),
            method="integer_program",
            ip_formulation="network_flow",
            evidence=["o0"],
            num_solutions=2,
        )


class _StoppingSolver:
    """A Pyomo solver stand-in whose solve stops with ``termination``."""

    def __init__(self, status, termination):
        self.status, self.termination = status, termination
        self.options = {}

    def solve(self, model, **kwargs):
        res = SolverResults()
        res.solver.status = self.status
        res.solver.termination_condition = self.termination
        return res


@pytest.mark.parametrize(
    "status, termination, condition, solver_status",
    [
        ("aborted", "maxTimeLimit", "max_time", "aborted"),
        ("aborted", "maxIterations", "max_iterations", "aborted"),
        ("error", "error", "solver_error", "error"),
        ("warning", "infeasible", "infeasible_or_zero_probability", "ok"),
    ],
)
@pytest.mark.parametrize("formulation", ["factor", "network_flow"])
def test_a_mip_solver_that_stops_gives_a_result(
    monkeypatch, status, termination, condition, solver_status, formulation
):
    # A limit or a failure is reported in the result; it raised RuntimeError.
    stub = _StoppingSolver(SolverStatus(status), PTC(termination))
    if formulation == "factor":
        monkeypatch.setattr(solve_module.pe, "SolverFactory", lambda name: stub)
        results = map_query(mex.abc_mn(), method="integer_program", solver="glpk")
    else:
        flow = importlib.import_module(
            "conin.algorithms.inference.pyomo.hmm_network_flow"
        )
        monkeypatch.setattr(flow, "_solver_factory", lambda *args: stub)
        results = map_query(
            hex_.sticky_h0_count_hmm(family="pyomo"),
            method="integer_program",
            ip_formulation="network_flow",
            evidence=["o0"] * 15,
        )
    assert results.solutions == () and results.solution is None
    assert results.termination_condition == condition
    assert results.status == solver_status
    if formulation == "factor":
        # Every outcome of the integer program has its results class.
        assert isinstance(results, IntegerProgramResults)
        assert results.cut_stats is None
    if solver_status != "ok":
        assert termination in results.termination_message


def test_network_flow_lp_that_stops_gives_a_result(monkeypatch):
    flow = importlib.import_module("conin.algorithms.inference.pyomo.hmm_network_flow")
    stub = _StoppingSolver(SolverStatus.aborted, PTC.maxTimeLimit)
    monkeypatch.setattr(flow, "_solver_factory", lambda *args: stub)
    results = map_query(
        hex_.sticky_hmm(),
        method="integer_program",
        ip_formulation="network_flow",
        evidence=["o0", "o1"],
    )
    assert results.solutions == () and results.termination_condition == "max_time"
    assert results.status == "aborted"


def test_or_topas_with_fewer_solutions_than_asked_for(monkeypatch):
    def solutions_for(model):
        _set_mn_assignment(model, {"A": 2, "B": 2, "C": 1})
        return [_AosSolution(model, objective=0.0)]

    _use_aos(monkeypatch, solutions_for)
    results = map_query(
        mex.abc_mn(),
        method="integer_program",
        solver="or_topas",
        num_solutions=3,
    )
    assert len(results.solutions) == 1
    assert results.termination_condition == "insufficient_solutions"
    assert results.status == "warning"
    assert results.termination_message.startswith(
        "Asked or_topas for 3 solutions, but it found only 1"
    )

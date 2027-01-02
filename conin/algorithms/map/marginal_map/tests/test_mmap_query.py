"""Marginal MAP queries: mmap_query, and map_query(variables=...)."""

import itertools
import math

import munch
import pyomo.environ as pyo
import pytest

import conin.examples.bayesian_network as bex
import conin.examples.dynamic_bayesian_network as dex
import conin.examples.hidden_markov_model as hex_
import conin.examples.markov_network as mex
from conin.algorithms.map import map_query
from conin.algorithms.map.marginal_map import mmap_query
from conin.algorithms.scoring import log_potential
from conin.constrained_models import ConstrainedGraphicalModel
from conin.constraints import pyomo_constraint_fn, smoek_constraint_fn
from conin.exceptions import InvalidInputError
from conin.graphical_models import DiscreteFactor, DiscreteMarkovNetwork
from conin.representations.methods import FULL_MAP_METHODS, MARGINAL_MAP_METHODS
from conin.tests.optional import needs_gurobi_minlp
from conin.util.progress import messages

both_methods = pytest.mark.parametrize(
    "method",
    ["variable_elimination", pytest.param("minlp", marks=needs_gurobi_minlp)],
)


def _ve(pgm, **kwds):
    return mmap_query(pgm, method="variable_elimination", **kwds)


# ---------------------------------------------------------------------
# Bayesian networks
# ---------------------------------------------------------------------


@pytest.mark.parametrize(
    "evidence",
    [
        {"test-result1": 0},
        {"test-result1": 0, "test-result2": 1},
        {"test-result1": 0, "test-result2": 0},
    ],
    ids=["one_positive", "one_positive_and_one_negative", "two_positive"],
)
def test_dbda_5_1_bn(evidence):
    results = _ve(bex.dbda_5_1_bn(), variables=["disease-state"], evidence=evidence)
    assert results.solution.states == {"disease-state": 1}


@pytest.mark.parametrize(
    "variables,evidence,expected",
    [
        (["B"], {"W": "w", "G": "g"}, {"B": "-b"}),
        (["B"], {"A": "-a"}, {"B": "-b"}),
        (["W", "G"], {"A": "a"}, {"W": "w", "G": "-g"}),
        (["W", "G"], {"B": "b"}, {"W": "w", "G": "-g"}),
        (["B"], {"R": "r", "W": "-w"}, {"B": "-b"}),
    ],
)
@both_methods
def test_holmes_bn(method, variables, evidence, expected):
    results = mmap_query(
        bex.holmes_bn(), method=method, variables=variables, evidence=evidence
    )
    assert results.solution.states == expected


def test_all_the_variables_is_the_full_query():
    bn = bex.cancer_bn()
    full = map_query(bn, method="variable_elimination").solution
    named = _ve(bn, variables=list(bn.nodes)).solution
    assert named.states == full.states
    assert named.log_potential == pytest.approx(full.log_potential)


@needs_gurobi_minlp
def test_all_the_variables_is_the_full_query_minlp():
    bn = bex.cancer_bn()
    full = map_query(bn, method="variable_elimination").solution
    named = mmap_query(bn, method="minlp", variables=list(bn.nodes)).solution
    assert named.states == full.states
    assert named.log_potential == pytest.approx(full.log_potential)


@both_methods
def test_map_query_runs_it(method):
    kwds = dict(method=method, variables=["Cancer"])
    bn = bex.cancer_bn()
    assert map_query(bn, **kwds).solution == mmap_query(bn, **kwds).solution


# ---------------------------------------------------------------------
# DBNs
# ---------------------------------------------------------------------


@both_methods
def test_dbn_stop_defaults_to_the_last_query_variable_time(method):
    dbn = dex.simple1_dbn()
    results = mmap_query(dbn, method=method, variables=[("A", 2)])
    assert list(results.solution.states) == [("A", 2)]
    with pytest.raises(InvalidInputError, match="Unknown query variable"):
        mmap_query(dbn, method=method, variables=[("A", 2)], stop=1)


# ---------------------------------------------------------------------
# HMMs
# ---------------------------------------------------------------------

OBSERVED = ["o0", "o1", "o1", "o0", "o1"]


@smoek_constraint_fn()
def _h0_at_time_2(model, data):
    return [model.V("H", 2, "h0") == 1]


def _hmm_marginals(hmm, observed, times, holds):
    """``{states at times: the summed P(hidden, observed)}``."""
    totals = {}
    for path in itertools.product(hmm.hidden_states, repeat=len(observed)):
        if holds(path):
            key = tuple(path[t] for t in times)
            p = math.exp(log_potential(hmm, list(path), observed=observed))
            totals[key] = totals.get(key, 0.0) + p
    return totals


@pytest.mark.parametrize("constrained", [False, True])
@pytest.mark.parametrize("times", [(1,), (0, 3), (1, 2, 4), (0, 1, 2, 3, 4)])
@pytest.mark.parametrize("as_dict", [False, True])
@both_methods
def test_hmm_matches_brute_force(method, constrained, times, as_dict):
    # Naming some of the hidden nodes raised KeyError.
    hmm = hex_.sticky_hmm()
    model = ConstrainedGraphicalModel(hmm, _h0_at_time_2) if constrained else hmm
    totals = _hmm_marginals(
        hmm, OBSERVED, times, lambda path: not constrained or path[2] == "h0"
    )
    evidence = dict(enumerate(OBSERVED)) if as_dict else OBSERVED
    results = mmap_query(
        model, method=method, variables=[("H", t) for t in times], evidence=evidence
    )
    states = results.solution.states
    assert list(states) == list(times)
    assert totals[tuple(states.values())] == pytest.approx(max(totals.values()))
    assert results.solution.log_potential == pytest.approx(
        math.log(max(totals.values()))
    )


@both_methods
def test_hmm_with_one_observation(method):
    hmm = hex_.sticky_hmm()
    results = mmap_query(hmm, method=method, variables=[("H", 0)], evidence=["o0"])
    totals = _hmm_marginals(hmm, ["o0"], (0,), lambda path: True)
    assert results.solution.log_potential == pytest.approx(
        math.log(max(totals.values()))
    )


def test_hmm_stop():
    kwds = dict(variables=[("H", 1)], evidence=OBSERVED)
    assert set(_ve(hex_.sticky_hmm(), stop=2, **kwds).solution.states) == {1}
    with pytest.raises(InvalidInputError, match="past the last observation"):
        _ve(hex_.sticky_hmm(), stop=9, **kwds)


@pytest.mark.parametrize(
    "variable,match",
    [(("E", 0), "both a query variable and evidence"), (("H", 9), "Unknown")],
)
def test_hmm_bad_query_variables(variable, match):
    with pytest.raises(InvalidInputError, match=match):
        _ve(hex_.sticky_hmm(), variables=[variable], evidence=OBSERVED)


# ---------------------------------------------------------------------
# Methods and arguments
# ---------------------------------------------------------------------


@pytest.mark.parametrize(
    "method", sorted(set(FULL_MAP_METHODS) - set(MARGINAL_MAP_METHODS))
)
@pytest.mark.parametrize("query", [map_query, mmap_query])
def test_the_full_map_methods_are_not_implemented(query, method):
    # Also if the variables are all those of the model.
    for variables in (["A"], ["A", "B", "C"]):
        with pytest.raises(
            NotImplementedError,
            match="only supported by the methods 'variable_elimination', 'minlp'",
        ):
            query(mex.abc_mn(), method=method, variables=variables)


@pytest.mark.parametrize(
    "method", sorted(set(MARGINAL_MAP_METHODS) - set(FULL_MAP_METHODS))
)
def test_the_marginal_map_methods_need_variables(method):
    with pytest.raises(NotImplementedError, match="only supports marginal MAP"):
        map_query(mex.abc_mn(), method=method)


def test_unknown_method():
    with pytest.raises(InvalidInputError, match="Unsupported inference type: typo"):
        mmap_query(mex.abc_mn(), method="typo", variables=["A"])


@pytest.mark.parametrize("method", list(MARGINAL_MAP_METHODS))
@pytest.mark.parametrize(
    "variables,evidence,match",
    [
        (["X"], None, "Unknown query variable 'X'"),
        (["A"], {"X": 0}, "Unknown evidence variable 'X'"),
        (["A"], {"B": 9}, "Unknown state 9 of the evidence variable 'B'"),
        (["A"], {"A": 0}, "'A' is both a query variable and evidence"),
    ],
)
def test_invalid_queries(method, variables, evidence, match):
    # Checked before the query is solved, so also without the MINLP solver.
    with pytest.raises(InvalidInputError, match=match):
        mmap_query(mex.abc_mn(), method=method, variables=variables, evidence=evidence)


def test_variables_are_needed():
    with pytest.raises(InvalidInputError, match="at least one variable"):
        _ve(mex.abc_mn(), variables=[])


def test_repeated_variables_count_once():
    results = _ve(mex.abc_mn(), variables=["B", "A", "B"])
    assert list(results.solution.states) == ["A", "B"]


def test_options(capsys):
    results = _ve(
        mex.abc_mn(),
        variables=["A"],
        evidence={"B": 0},
        solution_with_evidence=True,
        progress=True,
    )
    assert results.solution.states == {"A": 2, "B": 0}
    lines = messages(capsys.readouterr().out)
    assert lines[0].startswith("map_query(method='variable_elimination') on the ")
    assert lines[-1] == "Done: optimal, 1 solution"
    with pytest.raises(TypeError, match="Unexpected options .*: solver"):
        _ve(mex.abc_mn(), variables=["A"], solver="glpk")


# ---------------------------------------------------------------------
# minlp
# ---------------------------------------------------------------------


@needs_gurobi_minlp
def test_minlp_sums_over_the_assignments_that_satisfy_the_constraints():
    # A = 1 has the largest sum, unless the constraint leaves out B = 1, 2.
    mn = DiscreteMarkovNetwork(
        states={"A": [0, 1], "B": [0, 1, 2]},
        factors=[
            DiscreteFactor(["A", "B"], {(0, 0): 4, (1, 0): 3, (1, 1): 3, (1, 2): 3})
        ],
    )

    @pyomo_constraint_fn()
    def b_is_0(model, data):
        model.b = pyo.Constraint(expr=model.V("B", 0) == 1)

    def solve(pgm):
        return mmap_query(pgm, method="minlp", variables=["A"]).solution

    # The factor values are not normalised: the sums are 3 + 3 + 3 and 4.
    free, constrained = solve(mn), solve(ConstrainedGraphicalModel(mn, b_is_0))
    assert free.states == {"A": 1}
    assert free.log_potential == pytest.approx(math.log(9))
    assert constrained.states == {"A": 0}
    assert constrained.log_potential == pytest.approx(math.log(4))


@needs_gurobi_minlp
@pytest.mark.parametrize("found_by", ["builder", "solver"])
def test_minlp_without_a_solution(found_by):
    if found_by == "builder":
        factors = [DiscreteFactor(["A", "B"], [1, 1, 1, 1]), DiscreteFactor(["A"], {})]
    else:
        # Each state of B has probability zero with every A, but no single
        # factor shows it.
        factors = [
            DiscreteFactor(["A", "B"], {(0, 0): 1, (1, 1): 1}),
            DiscreteFactor(["B", "A"], {(0, 1): 1, (1, 0): 1}),
        ]
    mn = DiscreteMarkovNetwork(states={"A": [0, 1], "B": [0, 1]}, factors=factors)
    results = mmap_query(mn, method="minlp", variables=["A"])
    assert results.termination_condition == "infeasible_or_zero_probability"
    assert results.solution is None


@needs_gurobi_minlp
def test_minlp_options(capfd):
    results = mmap_query(
        mex.abc_mn(),
        method="minlp",
        variables=["A"],
        evidence={"B": 0},
        solver_options={"FeasibilityTol": 1e-9},
        solution_with_evidence=True,
        solver_output=True,
        progress=True,
    )
    assert results.solution.states == {"A": 2, "B": 0}
    assert results.solution.solver_objective > 0
    out = capfd.readouterr().out
    assert "map_query(method='minlp') on the 'pyomo_mmap_minlp'" in out
    assert "3 scenarios" in out and "FeasibilityTol" in out
    assert "Done: optimal, 1 solution" in out


@needs_gurobi_minlp
def test_minlp_time_limit():
    results = mmap_query(
        mex.abc_mn(),
        method="minlp",
        variables=["A"],
        solver_options={"TimeLimit": 0},
    )
    assert results.termination_condition == "max_time"
    assert results.solution is None


@pytest.mark.parametrize("solver", ["gurobi", "or_topas"])
def test_minlp_rejects_the_integer_program_solvers(solver):
    with pytest.raises(InvalidInputError, match="use 'gurobi_direct_minlp'"):
        mmap_query(mex.abc_mn(), method="minlp", variables=["A"], solver=solver)


def test_minlp_unavailable_solver(monkeypatch):
    solver = munch.Munch(available=lambda exception_flag: False)
    monkeypatch.setattr(pyo, "SolverFactory", lambda name: solver)
    with pytest.raises(RuntimeError, match="'nope' is not available"):
        mmap_query(mex.abc_mn(), method="minlp", variables=["A"], solver="nope")

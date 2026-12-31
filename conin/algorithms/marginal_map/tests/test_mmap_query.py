"""Tests of mmap_query, against enumeration."""

import importlib
import itertools
import math

import munch
import pyomo.environ as pyo
import pytest

import conin.examples.bayesian_network as bex
import conin.examples.dynamic_bayesian_network as dex
import conin.examples.hidden_markov_model as hex_
import conin.examples.markov_network as mex
from conin.algorithms.full_map.results import MapQueryResults, has_no_solution
from conin.algorithms.marginal_map import MarginalMapSolution, mmap_query
from conin.algorithms.scoring import log_potential
from conin.constrained_models import ConstrainedGraphicalModel
from conin.constraints import pyomo_constraint_fn, toulbar2_constraint_fn
from conin.exceptions import InvalidInputError
from conin.graphical_models import (
    DiscreteFactor,
    DiscreteMarkovNetwork,
    create_bn_from_dbn,
)
from conin.options import MINLPMarginalMapOptions
from conin.representations.pyomo import (
    PyomoBN_MMAP_MINLP_Representation,
    PyomoDBN_MMAP_MINLP_Representation,
    PyomoHMM_MMAP_MINLP_Representation,
    PyomoMN_MMAP_MINLP_Representation,
)

mmq = importlib.import_module("conin.algorithms.marginal_map.query")

try:
    minlp_solver_available = pyo.SolverFactory("gurobi_direct_minlp").available(
        exception_flag=False
    )
except Exception:
    minlp_solver_available = False

needs_minlp_solver = pytest.mark.skipif(
    not minlp_solver_available, reason="gurobi (>= 12) not installed"
)


def enumerate_marginals(model, query, evidence, feasible=lambda a: True):
    """``{q: log-marginal}`` of an MN or BN; ``q`` is a tuple of states."""
    marginals = {}
    nodes = list(model.nodes)
    for states in itertools.product(*(model.states_of(n) for n in nodes)):
        a = dict(zip(nodes, states))
        if any(a[n] != v for n, v in evidence.items()) or not feasible(a):
            continue
        q = tuple(a[n] for n in query)
        marginals[q] = marginals.get(q, 0.0) + math.exp(log_potential(model, a))
    return {q: math.log(p) for q, p in marginals.items() if p > 0}


def check(results, marginals, query):
    """Check that ``results`` are the best of ``marginals``."""
    assert type(results) is MapQueryResults
    assert results.termination_condition == "optimal"
    assert len(results.solutions) == 1
    solution = results.solution
    assert type(solution) is MarginalMapSolution
    assert list(solution.states) == query
    best = max(marginals.values())
    assert solution.log_potential == pytest.approx(best, rel=1e-9)
    assert marginals[tuple(solution.states.values())] == pytest.approx(best)
    assert solution.solver_objective > 0


def mmap_differs_mn():
    """The MAP state of A is 0, and its marginal MAP state is 1."""
    return DiscreteMarkovNetwork(
        states={"A": [0, 1], "B": [0, 1, 2], "C": [0, 1]},
        factors=[
            DiscreteFactor(
                ["A", "B"], {(0, 0): 4, (1, 0): 3, (1, 1): 3, (1, 2): 3, (0, 1): 0}
            ),
            DiscreteFactor(["B", "C"], [1, 2, 3, 1, 2, 2]),
        ],
    )


# ---------------------------------------------------------------------
# Solutions
# ---------------------------------------------------------------------


@needs_minlp_solver
@pytest.mark.parametrize("evidence", [{}, {"C": 1}])
@pytest.mark.parametrize("query", [["A"], ["A", "B"]])
def test_mn(query, evidence):
    mn = mmap_differs_mn()
    results = mmap_query(mn, method="minlp", variables=query, evidence=evidence)
    check(results, enumerate_marginals(mn, query, evidence), query)


@needs_minlp_solver
def test_marginal_map_is_not_the_map_state():
    mn = DiscreteMarkovNetwork(
        states={"A": [0, 1], "B": [0, 1]},
        factors=[DiscreteFactor(["A", "B"], {(0, 0): 4, (1, 0): 3, (1, 1): 3})],
    )
    full = mmap_query(mn, method="minlp")
    marginal = mmap_query(mn, method="minlp", variables=["A"])
    assert full.solution.states == {"A": 0, "B": 0}
    assert full.solution.log_potential == pytest.approx(math.log(4))
    assert marginal.solution.states == {"A": 1}
    assert marginal.solution.log_potential == pytest.approx(math.log(6))


@needs_minlp_solver
def test_bn():
    bn = bex.cancer_bn()
    evidence = {"Xray": bn.states_of("Xray")[0]}
    query = [n for n in bn.nodes if n in ("Cancer", "Smoker")]
    results = mmap_query(bn, method="minlp", variables=query, evidence=evidence)
    check(results, enumerate_marginals(bn, query, evidence), query)


@needs_minlp_solver
def test_dbn_is_unrolled_to_the_latest_time_of_the_query():
    dbn = dex.simple1_dbn()
    bn = create_bn_from_dbn(dbn=dbn, start=0, stop=2)
    query = [n for n in bn.nodes if n[1] == 2][:1]
    results = mmap_query(dbn, method="minlp", variables=query)
    check(results, enumerate_marginals(bn, query, {}), query)


@needs_minlp_solver
@pytest.mark.parametrize("as_dict", [False, True])
def test_hmm(as_dict):
    hmm = hex_.sticky_hmm()
    observed = ["o0", "o1", "o1", "o0", "o0"]
    marginals = {}
    for hidden in itertools.product(["h0", "h1"], repeat=4):
        p = math.exp(log_potential(hmm, list(hidden), observed=observed[:4]))
        q = (hidden[0], hidden[2])
        marginals[q] = marginals.get(q, 0.0) + p
    results = mmap_query(
        hmm,
        method="minlp",
        variables=[("H", 2), ("H", 0)],
        evidence=dict(enumerate(observed)) if as_dict else observed,
        stop=3,
    )
    check(results, {q: math.log(p) for q, p in marginals.items()}, [0, 2])


@pyomo_constraint_fn()
def b_or_c(model, data):
    model.b_or_c = pyo.Constraint(expr=model.V("B", 1) + model.V("C", 1) >= 1)


@needs_minlp_solver
def test_constraints_restrict_the_sum():
    mn = mmap_differs_mn()
    results = mmap_query(
        ConstrainedGraphicalModel(mn, b_or_c), method="minlp", variables=["A"]
    )
    marginals = enumerate_marginals(
        mn, ["A"], {}, feasible=lambda a: a["B"] == 1 or a["C"] == 1
    )
    assert marginals != enumerate_marginals(mn, ["A"], {})
    check(results, marginals, ["A"])


# ---------------------------------------------------------------------
# No solution
# ---------------------------------------------------------------------


@needs_minlp_solver
def test_no_solution_found_by_the_solver():
    # Each scenario has probability zero for every A, but no factor shows it.
    mn = DiscreteMarkovNetwork(
        states={"A": [0, 1], "B": [0, 1]},
        factors=[
            DiscreteFactor(["A", "B"], {(0, 0): 1, (1, 1): 1}),
            DiscreteFactor(["B", "A"], {(0, 1): 1, (1, 0): 1}),
        ],
    )
    results = mmap_query(mn, method="minlp", variables=["A"])
    assert has_no_solution(results) and results.solution is None


@needs_minlp_solver
def test_no_solution_found_when_building():
    @pyomo_constraint_fn()
    def never(model, data):
        model.never = pyo.Constraint(expr=model.V("A", 1) + model.V("B", 1) >= 3)

    results = mmap_query(
        ConstrainedGraphicalModel(mmap_differs_mn(), never),
        method="minlp",
        variables=["A"],
    )
    assert has_no_solution(results) and results.solution is None


# ---------------------------------------------------------------------
# Options
# ---------------------------------------------------------------------


@needs_minlp_solver
def test_options(capfd):
    mn = mmap_differs_mn()
    options = MINLPMarginalMapOptions(
        solver_options={"FeasibilityTol": 1e-9},
        solution_with_evidence=True,
        W=-1.0,
        progress=True,
    )
    results = mmap_query(
        mn, method="minlp", variables=["A"], evidence={"C": 0}, options=options
    )
    assert results.solution.states.keys() == {"A", "C"}
    # W only scales the objective.
    marginals = enumerate_marginals(mn, ["A"], {"C": 0})
    assert results.solution.log_potential == pytest.approx(max(marginals.values()))
    out = capfd.readouterr().out
    assert "mmap_query(method='minlp') on the 'pyomo_mmap_minlp'" in out
    assert "3 scenarios" in out and "Done: optimal, 1 solution" in out


def test_unavailable_solver(monkeypatch):
    solver = munch.Munch(available=lambda exception_flag: False)
    monkeypatch.setattr(pyo, "SolverFactory", lambda name: solver)
    with pytest.raises(RuntimeError, match="'nope' is not available"):
        mmap_query(mmap_differs_mn(), method="minlp", solver="nope")


def test_invalid_options():
    with pytest.raises(TypeError, match="Unexpected options for mmap_query"):
        mmap_query(mmap_differs_mn(), method="minlp", num_solutions=2)
    with pytest.raises(InvalidInputError, match="solution_with_evidence"):
        mmap_query(
            hex_.sticky_hmm(),
            method="minlp",
            evidence=["o0"],
            solution_with_evidence=True,
        )


# ---------------------------------------------------------------------
# Inputs and dispatch
# ---------------------------------------------------------------------


def test_invalid_queries():
    mn = mex.abc_mn()
    with pytest.raises(InvalidInputError, match="Unsupported marginal MAP method"):
        mmap_query(mn, method="viterbi")
    with pytest.raises(InvalidInputError, match="at least one variable"):
        mmap_query(mn, method="minlp", variables=[])
    with pytest.raises(InvalidInputError, match="must be a dict, got list"):
        mmap_query(mn, method="minlp", evidence=[0])
    with pytest.raises(InvalidInputError, match="past the last observation"):
        mmap_query(hex_.sticky_hmm(), method="minlp", evidence=["o0"], stop=3)
    with pytest.raises(InvalidInputError, match="start"):
        mmap_query(dex.simple1_dbn(), method="minlp", start=1)
    with pytest.raises(TypeError):
        mmap_query("model", method="minlp")


@needs_minlp_solver
def test_unknown_query_variable():
    with pytest.raises(InvalidInputError, match="Unknown query variable 'X'"):
        mmap_query(mex.abc_mn(), method="minlp", variables=["X"])


def test_unsupported_constraint_family():
    @toulbar2_constraint_fn()
    def noop(M, D):
        pass

    with pytest.raises(InvalidInputError, match="No 'pyomo_mmap_minlp' representation"):
        mmap_query(ConstrainedGraphicalModel(mex.abc_mn(), noop), method="minlp")


@pytest.mark.parametrize(
    "cls, solve",
    [
        (PyomoMN_MMAP_MINLP_Representation, "_minlp"),
        (PyomoBN_MMAP_MINLP_Representation, "_minlp"),
        (PyomoDBN_MMAP_MINLP_Representation, "_minlp"),
        (PyomoHMM_MMAP_MINLP_Representation, "_hmm_minlp"),
    ],
)
def test_overloads(monkeypatch, cls, solve):
    for name in ("_minlp", "_hmm_minlp"):
        monkeypatch.setattr(mmq, name, lambda repn, q, name=name: name)
    assert mmq._solve_mmap_query(cls.__new__(cls), munch.Munch()) == solve


def test_no_overload_for_other_representations():
    with pytest.raises(TypeError):
        mmq._solve_mmap_query(object(), munch.Munch())

"""Tests for the "pyomo_mmap_minlp" representations."""

import itertools
import math
import random

import pyomo.environ as pyo
import pytest
from pyomo.core.expr.visitor import identify_variables

import conin.examples.bayesian_network as bex
import conin.examples.dynamic_bayesian_network as dex
import conin.examples.hidden_markov_model as hex_
import conin.examples.markov_network as mex
from conin.constrained_models import ConstrainedGraphicalModel
from conin.constraints import pyomo_constraint_fn, smoek_constraint_fn
from conin.exceptions import InfeasibleQueryError, InvalidInputError
from conin.graphical_models import DiscreteFactor, DiscreteMarkovNetwork
from conin.representations.pyomo import (
    PyomoBN_MMAP_MINLP_Representation,
    PyomoDBN_MMAP_MINLP_Representation,
    PyomoHMM_MMAP_MINLP_Representation,
    PyomoMN_MMAP_MINLP_Representation,
    build_pyomo_mn_mmap_minlp_representation,
)

KIND = "pyomo_mmap_minlp"
TOL = 1e-7

try:
    gurobi_available = pyo.SolverFactory("gurobi_direct_minlp").available(
        exception_flag=False
    )
except Exception:
    gurobi_available = False


def marginals(repn, query, evidence=None, feasible=lambda a: True):
    """``{q: P(q)}`` by enumeration of the factor representation."""
    evidence = evidence or {}
    index = {n: repn._index(n) for n in repn.nodes}
    weight = {}
    scope = {}
    for f, x, i in repn.assignment:
        scope.setdefault((f, x), {})[i] = repn.assignment[f, x, i]
    for (f, x), row in scope.items():
        key = frozenset((i, s.value) for i, s in row.items())
        weight.setdefault(f, {})[key] = math.exp(repn.w.get((f, x), -math.inf))
    nodes_of = {f: list(scope[f, x[0]]) if x else [] for f, x in repn.X.items()}

    result = {}
    values = [[s.value for s in repn.S[index[n]]] for n in repn.nodes]
    for states in itertools.product(*values):
        a = dict(zip(repn.nodes, states))
        q = tuple(a[n] for n in query)
        result.setdefault(q, 0.0)
        if any(a[n] != v for n, v in evidence.items()) or not feasible(a):
            continue
        by_index = {index[n]: v for n, v in a.items()}
        result[q] += math.prod(
            weight.get(f, {}).get(frozenset((i, by_index[i]) for i in nodes), 0.0)
            for f, nodes in nodes_of.items()
        )
    return result


def holds(con):
    body = pyo.value(con.body)
    return (not con.has_lb() or body >= pyo.value(con.lower) - TOL) and (
        not con.has_ub() or body <= pyo.value(con.upper) + TOL
    )


def best_value(model, query, q):
    """``exp(W) * max sum_k y[k]`` of the MINLP with the query states ``q``.

    It is 0 if the MINLP is infeasible for ``q``.
    """
    on = dict(zip(query, q))
    for node, state in model.V:
        model.V[node, state].value = int(on[node] == state.value)
    for index in model.r:
        model.r[index].value = 0
    # c2 and c5 leave one configuration for each factor.
    for f in model.c2:
        for x in [x for g, x in model.r if g == f]:
            model.r[f, x].value = 1
            if all(holds(model.c5[i]) for i in model.c5 if i[0] == f):
                break
            model.r[f, x].value = 0
    if not all(
        holds(con)
        for c in (model.c1, model.c2, model.c5, model.c_query)
        for con in c.values()
    ):
        return 0.0

    total = 0.0
    for k in model.z:
        model.rho[k].set_value(0, skip_validation=True)
        model.rho[k].value = -pyo.value(model.c_rho[k].body - model.c_rho[k].upper)
        assert holds(model.c_rho[k])
        lb, ub = model.rho[k].bounds
        assert lb - TOL <= model.rho[k].value <= ub + TOL
        linked = [model.c_zero[i] for i in model.c_zero if i[0] == k]
        linked += [model.c_bigm[i] for i in model.c_bigm if i[1] == k]
        model.z[k].value = 0
        assert all(holds(con) for con in linked)
        model.z[k].value = 1
        if not all(holds(con) for con in linked):
            model.z[k].value = 0
        exp_ub = math.exp(model.rho[k].value - pyo.value(model.W))
        model.y[k].value = min(exp_ub, model.y[k].ub * model.z[k].value)
        assert holds(model.c_exp[k]) and holds(model.c_yz[k])
        total += model.y[k].value
    if not holds(model.c_feasible):
        return 0.0
    assert pyo.value(model.o) == pytest.approx(total)
    return total * math.exp(pyo.value(model.W))


def check(repn, query, evidence=None, feasible=lambda a: True, **kwds):
    """Check that the objective of the MINLP is ``P(q)`` for every ``q``."""
    expected = marginals(repn, query, evidence, feasible)
    assert max(expected.values()) > 0
    model = repn.create_model(variables=query, evidence=evidence, **kwds)
    for q, value in expected.items():
        assert best_value(model, query, q) == pytest.approx(value, rel=1e-6, abs=1e-15)
    return model


def random_mn(seed, zeros):
    """A Markov network over five variables with a share ``zeros`` of zero weights."""
    rng = random.Random(seed)
    states = {"A": [0, 1, 2], "B": [0, 1], "C": [0, 1, 2], "D": [0, 1], "E": [0, 1]}
    factors = []
    for nodes in ("AB", "BC", "ACD", "CD", "DE", "E"):
        keys = itertools.product(*(states[n] for n in nodes))
        values = {
            key if len(nodes) > 1 else key[0]: rng.uniform(0.01, 1)
            for key in keys
            if rng.random() >= zeros
        }
        factors.append(DiscreteFactor(nodes=list(nodes), values=values))
    return DiscreteMarkovNetwork(states=states, factors=factors)


# ---------------------------------------------------------------------
# The objective is the marginal of the query variables
# ---------------------------------------------------------------------


def test_finite_weights():
    repn = random_mn(0, zeros=0).representation(KIND)
    model = check(repn, ["A", "B"], {"E": 1})
    assert len(model.y) == 6  # the states of C and D
    # No row has probability zero, so this is the formulation for finite weights.
    assert len(model.c_zero) == 0
    assert len(model.r) == 6 + 2 + 3  # AB, the B of BC and the A of ACD


@pytest.mark.parametrize("seed", [0, 2, 4, 6, 7, 8])
def test_zero_weights(seed):
    check(random_mn(seed, zeros=0.3).representation(KIND), ["A", "B"], {"E": 1})


def test_infeasible_if_every_assignment_has_probability_zero():
    # Each scenario (state of B) has a finite weight for some state of A in
    # each factor, but never for the same one.
    mn = DiscreteMarkovNetwork(
        states={"A": [0, 1], "B": [0, 1]},
        factors=[
            DiscreteFactor(["A", "B"], {(0, 0): 1, (1, 1): 1}),
            DiscreteFactor(["B", "A"], {(0, 1): 1, (1, 0): 1}),
        ],
    )
    model = mn.representation(KIND).create_model(variables=["A"])
    assert [best_value(model, ["A"], (a,)) for a in (0, 1)] == [0, 0]


def test_factor_without_nonzero_weights():
    mn = DiscreteMarkovNetwork(
        states={"A": [0, 1], "B": [0, 1]},
        factors=[
            DiscreteFactor(["A", "B"], [1, 2, 3, 4]),
            DiscreteFactor(["A"], [0, 0]),
        ],
    )
    with pytest.raises(InfeasibleQueryError):
        mn.representation(KIND).create_model(variables=["A"])


def test_only_finite_weights_have_terms():
    # B = 1 has weight zero with A = 0, and A = 2 with every B.
    mn = DiscreteMarkovNetwork(
        states={"A": [0, 1, 2], "B": [0, 1]},
        factors=[DiscreteFactor(["A", "B"], {(0, 0): 1, (1, 0): 2, (1, 1): 3})],
    )
    model = check(mn.representation(KIND), ["A"])
    assert len(model.r) == 2
    assert list(model.c_zero) == [(1, "A_B")]
    r_terms = {
        k: [v for v in identify_variables(con.body) if v.parent_component() is model.r]
        for k, con in model.c_rho.items()
    }
    assert [len(terms) for terms in r_terms.values()] == [2, 1]


def test_scenarios_of_probability_zero_are_omitted():
    mn = DiscreteMarkovNetwork(
        states={"A": [0, 1], "B": [0, 1, 2]},
        factors=[
            DiscreteFactor(["A", "B"], {(0, 0): 1, (0, 1): 2, (1, 0): 3, (1, 1): 4}),
            DiscreteFactor(["B"], [0, 1, 1]),
        ],
    )
    model = check(mn.representation(KIND), ["A"])
    assert len(model.y) == 1


def test_all_nodes_are_query_variables_by_default():
    repn = mex.abc_mn().representation(KIND)
    model = repn.create_model(evidence={"A": 1})
    assert {node for node, _ in model.V} == {"B", "C"}
    assert len(model.y) == 1
    check(repn, ["A", "B", "C"])


@pytest.mark.parametrize("W", [None, 0.0, -3.0])
def test_shift_does_not_change_the_marginals(W):
    check(random_mn(1, zeros=0).representation(KIND), ["A", "B"], W=W)


def test_scenario_log_values():
    repn = random_mn(2, zeros=0.3).representation(KIND)
    model = repn.create_model(variables=["A", "B"]).clone()
    data = model._mmap_data
    assert data.scenario_states(0).keys() == {"C", "D", "E"}
    for (a, b), value in marginals(repn, ["A", "B"]).items():
        rho = data.scenario_log_values({"A": a, "B": b})
        assert len(rho) == len(model.y)
        assert sum(math.exp(x) for x in rho) == pytest.approx(value)


def test_greedy_shift_scales_the_objective():
    repn = random_mn(1, zeros=0).representation(KIND)
    model = repn.create_model(variables=["A", "B"])
    best = max(marginals(repn, ["A", "B"]).values())
    # W is the log-marginal of a query state, so the optimal objective is >= 1.
    assert best / math.exp(pyo.value(model.W)) >= 1 - 1e-9


# ---------------------------------------------------------------------
# Constraints
# ---------------------------------------------------------------------


@pyomo_constraint_fn()
def at_most_two_ones(model, data):
    model.count = pyo.Constraint(expr=sum(model.V(n, 1) for n in "ABCD") <= 2)


@pytest.mark.parametrize("zeros, seed", [(0, 0), (0.2, 3), (0.2, 4)])
def test_constraint_on_query_and_nuisance_variables(zeros, seed):
    cmodel = ConstrainedGraphicalModel(random_mn(seed, zeros), at_most_two_ones)
    model = check(
        cmodel.representation(KIND),
        ["A", "B"],
        feasible=lambda a: sum(a[n] == 1 for n in "ABCD") <= 2,
    )
    assert len(model.c_bigm) > 0


def test_equality_constraint():
    @pyomo_constraint_fn()
    def same(model, data):
        model.same = pyo.Constraint(expr=model.V("A", 1) == model.V("C", 1))

    check(
        ConstrainedGraphicalModel(random_mn(0, 0), same).representation(KIND),
        ["A", "B"],
        {"E": 0},
        feasible=lambda a: (a["A"] == 1) == (a["C"] == 1),
    )


def test_constraints_without_nuisance_or_query_variables():
    @pyomo_constraint_fn()
    def separable(model, data):
        assert data.variables == ["A", "B"] and data.evidence == {"E": 0}
        model.on_q = pyo.Constraint(expr=model.V("A", 1) + model.V("B", 1) <= 1)
        model.on_s = pyo.Constraint(expr=model.V("C", 1) + model.V("D", 1) <= 1)

    model = check(
        ConstrainedGraphicalModel(random_mn(0, 0), separable).representation(KIND),
        ["A", "B"],
        {"E": 0},
        feasible=lambda a: not a["A"] == a["B"] == 1 and not a["C"] == a["D"] == 1,
    )
    # Imposed on q, and by omitting one of the six scenarios.
    assert len(model.c_query) == 1
    assert len(model.c_bigm) == 0
    assert len(model.y) == 5


def test_fixed_variables():
    @pyomo_constraint_fn()
    def fix(model, data):
        model.V("A", 1).fix(1)
        model.V("C", 0).fix(0)

    check(
        ConstrainedGraphicalModel(random_mn(0, 0), fix).representation(KIND),
        ["A", "B"],
        feasible=lambda a: a["A"] == 1 and a["C"] != 0,
    )


def test_smoek_constraint():
    @smoek_constraint_fn()
    def differ(model, data):
        return model.V("A", 1) + model.V("C", 1) <= 1

    check(
        ConstrainedGraphicalModel(random_mn(0, 0), differ).representation(KIND),
        ["A", "B"],
        feasible=lambda a: not (a["A"] == a["C"] == 1),
    )


def test_infeasible_constraints():
    @pyomo_constraint_fn()
    def never(model, data):
        model.never = pyo.Constraint(expr=model.V("A", 1) + model.V("C", 1) >= 3)

    repn = ConstrainedGraphicalModel(random_mn(0, 0), never).representation(KIND)
    with pytest.raises(InfeasibleQueryError):
        repn.create_model(variables=["A", "B"])


def test_unsupported_constraints():
    @pyomo_constraint_fn()
    def product(model, data):
        model.p = pyo.Constraint(expr=model.V("A", 1) * model.V("C", 1) <= 0)

    @pyomo_constraint_fn()
    def auxiliary(model, data):
        model.t = pyo.Var(within=pyo.Binary)
        model.a = pyo.Constraint(expr=model.V("A", 1) <= model.t)

    for con, match in [(product, "nonlinear"), (auxiliary, "uses 't'")]:
        repn = ConstrainedGraphicalModel(random_mn(0, 0), con).representation(KIND)
        with pytest.raises(NotImplementedError, match=match):
            repn.create_model(variables=["A"])


# ---------------------------------------------------------------------
# Model types and queries
# ---------------------------------------------------------------------


def test_mn_builder():
    repn = build_pyomo_mn_mmap_minlp_representation(mex.abc_zero_mn())
    assert type(repn) is PyomoMN_MMAP_MINLP_Representation
    assert repn.kind == KIND
    check(repn, ["A"])


def test_bn():
    repn = bex.cancer_bn().representation(KIND)
    assert type(repn) is PyomoBN_MMAP_MINLP_Representation
    check(repn, ["Cancer", "Smoker"], {"Xray": repn.S["Xray"][0].value})


def test_dbn():
    repn = dex.simple1_dbn().representation(KIND, stop=2)
    assert type(repn) is PyomoDBN_MMAP_MINLP_Representation
    check(repn, list(repn.nodes)[:2])


def test_hmm():
    hmm = hex_.sticky_hmm()
    repn = hmm.representation(KIND, stop=3)
    assert type(repn) is PyomoHMM_MMAP_MINLP_Representation
    observed = ["o0", "o0", "o1", "o0"]
    query = [("H", 0), ("H", 3)]
    model = repn.create_model(variables=query, evidence=observed)
    expected = marginals(repn, query, {("E", t): o for t, o in enumerate(observed)})
    for q, value in expected.items():
        assert best_value(model, query, q) == pytest.approx(value)


@pytest.mark.parametrize(
    "variables, evidence, match",
    [
        (["X"], None, "Unknown query variable"),
        (["A"], {"X": 0}, "Unknown evidence node"),
        (["A"], {"B": 9}, "has no state"),
        (["A"], {"A": 0}, "is in the evidence"),
    ],
)
def test_invalid_queries(variables, evidence, match):
    repn = random_mn(0, 0).representation(KIND)
    with pytest.raises(InvalidInputError, match=match):
        repn.create_model(variables=variables, evidence=evidence)


# ---------------------------------------------------------------------
# Global optimization
# ---------------------------------------------------------------------


@pytest.mark.skipif(not gurobi_available, reason="gurobi (>= 12) not installed")
@pytest.mark.parametrize("constraint", [None, at_most_two_ones])
@pytest.mark.parametrize("seed", [0, 3, 4])
def test_solve(seed, constraint):
    query = ["A", "B"]
    cmodel = ConstrainedGraphicalModel(
        random_mn(seed, zeros=0.2 if seed else 0), constraint
    )
    repn = cmodel.representation(KIND)
    expected = marginals(
        repn,
        query,
        feasible=lambda a: not constraint or sum(a[n] == 1 for n in "ABCD") <= 2,
    )
    model = repn.create_model(variables=query)
    results = pyo.SolverFactory("gurobi_direct_minlp").solve(model)
    pyo.assert_optimal_termination(results)
    states = {n: s.value for n, s in model.V if pyo.value(model.V[n, s]) > 0.5}
    best = max(expected.values())
    assert expected[tuple(states[n] for n in query)] == pytest.approx(best)
    log_value = pyo.value(model.W) + math.log(pyo.value(model.o))
    assert log_value == pytest.approx(math.log(best), abs=1e-4)

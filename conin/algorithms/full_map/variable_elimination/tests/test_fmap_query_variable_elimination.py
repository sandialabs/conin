"""fmap_query(method="variable_elimination") on every model type: the options
that only variable elimination has, and the HMM time range."""

from conin.algorithms.full_map.results import MapQueryResults
import pytest

from conin.examples.tests.expected import expected_states
import conin.examples.bayesian_network as bex
import conin.examples.dynamic_bayesian_network as dex
import conin.examples.hidden_markov_model as hex_
import conin.examples.markov_network as mex
from conin.algorithms.feasibility import is_feasible
from conin.constrained_models import ConstrainedGraphicalModel
from conin.exceptions import InvalidInputError
from conin.algorithms.full_map import fmap_query
from conin.util.progress import messages
from conin.constraints import (
    FactorOracleConstraint,
    oracle_constraint_fn,
)
from conin.graphical_models import (
    DiscreteFactor,
    DiscreteMarkovNetwork,
    HiddenMarkovModel,
)
from conin.algorithms.full_map.variable_elimination.solve import _max_product
from conin.examples.tests.builders import in_family


def _ve(pgm, **kwds):
    return fmap_query(pgm, method="variable_elimination", **kwds)


def _states(results):
    return results.solution.states


# ---------------------------------------------------------------------
# Markov and Bayesian networks
# ---------------------------------------------------------------------


def test_mn_solution():
    example = mex.abc_mn()
    results = _ve(example)
    assert _states(results) == expected_states("abc_mn")
    assert results.solve_time >= 0
    assert isinstance(results, MapQueryResults)


def test_mn_partial_query_and_evidence_in_the_solution():
    results = _ve(
        mex.abc_mn(),
        variables=["A"],
        evidence={"B": 0},
        solution_with_evidence=True,
    )
    assert _states(results) == {"A": 2, "B": 0}


def test_bn_solution():
    example = in_family(bex.cancer_dyspnoea_xray_differ_bn(), "factor_oracle")
    assert _states(_ve(example)) == expected_states("cancer_dyspnoea_xray_differ_bn")


def test_unknown_options_raise():
    # They used to be ignored, so a misspelt option had no effect.
    with pytest.raises(TypeError, match="Unexpected options .*: solver"):
        _ve(mex.abc_mn(), solver="glpk")


def test_mn_writes_the_factor_model(tmp_path):
    filename = tmp_path / "model.uai"
    _ve(
        in_family(mex.abc_all_different_mn(), "factor_oracle"),
        write_uai_file=str(filename),
    )
    assert filename.read_text().startswith("MARKOV")


# ---------------------------------------------------------------------
# Dynamic Bayesian networks
# ---------------------------------------------------------------------


def test_dbn_stop_none_means_one():
    example = in_family(dex.simple1_steady_dbn(), "factor_oracle")
    results = _ve(example, stop=None)
    assert _states(results) == expected_states("simple1_steady_dbn")
    assert _states(results) == _states(_ve(example, stop=1))


# ---------------------------------------------------------------------
# HMMs
# ---------------------------------------------------------------------

OBSERVED = ["o0", "o1", "o1", "o0", "o1"]


def test_hmm_shapes_the_hidden_states():
    hmm = hex_.sticky_hmm()
    as_list = _ve(hmm, evidence=OBSERVED)
    as_dict = _ve(hmm, evidence=dict(enumerate(OBSERVED)))
    assert isinstance(_states(as_list), list) and len(_states(as_list)) == 5
    assert _states(as_dict) == dict(enumerate(_states(as_list)))


def test_hmm_start_and_stop():
    results = _ve(hex_.sticky_hmm(), evidence=OBSERVED, start=0, stop=2)
    assert len(_states(results)) == 3


@pytest.mark.parametrize(
    "evidence,match",
    [(None, "must be a list, a tuple or a dict"), (OBSERVED, "stop")],
)
def test_hmm_bad_observations(evidence, match):
    kwargs = dict(stop=10) if evidence is not None else {}
    with pytest.raises(InvalidInputError, match=match):
        _ve(hex_.sticky_hmm(), evidence=evidence, **kwargs)


def test_hmm_progress(capsys):
    _ve(hex_.sticky_hmm(), evidence=OBSERVED, progress=True)
    lines = messages(capsys.readouterr().out)
    assert lines[1].startswith("Eliminating variables: ")
    assert lines[2:] == ["Solved: optimal", "Done: optimal, 1 solution"]


# ---------------------------------------------------------------------
# Constraints over one node
# ---------------------------------------------------------------------
#
# The materialised factor of a constraint over one node is keyed by the
# node's states, not by 1-tuples (1-tuples raised KeyError for every such
# constraint, feasible or not).


def _one_node_constraints():
    from conin.constraints import smoek_constraint_fn, oracle_constraint_fn

    @smoek_constraint_fn()
    def a_is_0(model):
        return [model.V("A", 0) == 1]

    @oracle_constraint_fn(nodes=["A"])
    def a_is_not_2(assignment):
        return assignment["A"] != 2

    return [a_is_0, a_is_not_2]


@pytest.mark.parametrize("index", [0, 1], ids=["smoek", "factor_oracle"])
def test_mn_constraint_over_one_node(index):
    from conin.constrained_models import ConstrainedGraphicalModel

    constraint = _one_node_constraints()[index]
    cmodel = ConstrainedGraphicalModel(mex.abc_mn(), constraint)
    states = fmap_query(cmodel, method="variable_elimination").solution.states
    assert is_feasible(cmodel, {k: states[k] for k in ("A", "B", "C")})
    # The unconstrained MAP state of A is 2
    assert expected_states("abc_mn")["A"] == 2 and states["A"] != 2


def _hmm_never_x_at_time_1():
    from conin.constrained_models import ConstrainedGraphicalModel
    from conin.constraints import smoek_constraint_fn

    hmm = HiddenMarkovModel(
        start_probs={"x": 0.6, "y": 0.4},
        transition_probs={
            ("x", "x"): 0.7,
            ("x", "y"): 0.3,
            ("y", "x"): 0.4,
            ("y", "y"): 0.6,
        },
        emission_probs={
            ("x", "a"): 0.8,
            ("x", "b"): 0.2,
            ("y", "a"): 0.3,
            ("y", "b"): 0.7,
        },
    )

    @smoek_constraint_fn()
    def never_x_at_time_1(model, data):
        return [model.V("H", 1, "x") == 0]

    return ConstrainedGraphicalModel(hmm, never_x_at_time_1)


def test_hmm_constraint_over_one_node():
    cmodel = _hmm_never_x_at_time_1()
    results = fmap_query(
        cmodel, method="variable_elimination", evidence=["a", "a", "a"]
    )
    assert results.solution.states[1] == "y"
    # The same MAP assignment as the unconstrained Viterbi path with y at time 1
    unconstrained = fmap_query(cmodel.model, method="viterbi", evidence=["a"] * 3)
    assert unconstrained.solution.states == ["x", "x", "x"]
    assert results.solution.states == ["x", "y", "x"]


def _abc_all_different():
    @oracle_constraint_fn(nodes=["A", "B", "C"])
    def all_different(states):
        return len(set(states.values())) == 3

    return all_different


def test_variable_elimination_rejects_pyomo_constraints():
    """Regression: this used to raise a TypeError."""
    example = bex.cancer_dyspnoea_xray_differ_bn(family="pyomo")
    with pytest.raises(
        InvalidInputError, match="No 'variable_elimination' representation"
    ):
        fmap_query(example, method="variable_elimination")


def _recording_constraint(seen, nodes):
    def scope(data):
        seen.append(data)
        return nodes

    return FactorOracleConstraint(func=lambda s: True, nodes=scope, name="rec")


def test_queries_do_not_rematerialise_the_constraints():
    seen = []
    cmodel = ConstrainedGraphicalModel(
        bex.cancer_bn(), _recording_constraint(seen, ["Smoker"])
    )
    repn = cmodel.representation("variable_elimination")
    assert len(seen) == 1
    # Queries on the representation use the materialised factors
    _max_product(repn.ve_model, variables=None, evidence={"Smoker": 0})
    _max_product(repn.ve_model, variables=None, evidence=None)
    assert len(seen) == 1


def test_one_repn_serves_several_queries():
    cmodel = in_family(bex.cancer_dyspnoea_xray_differ_bn(), "factor_oracle")
    repn = cmodel.representation("variable_elimination")
    n_factors = len(repn.ve_model.factors)
    r1 = _max_product(repn.ve_model, variables=None, evidence={"Smoker": 0})
    r2 = _max_product(repn.ve_model, variables=None, evidence=None)
    assert "Smoker" not in r1.solutions[0].states
    assert r2.solutions[0].states["Smoker"] == 1
    assert len(repn.ve_model.factors) == n_factors


def test_write_uai_file_writes_the_constrained_model(tmp_path):
    from conin.io import load_model

    cmodel = in_family(bex.cancer_dyspnoea_xray_differ_bn(), "factor_oracle")
    repn = cmodel.representation("variable_elimination")
    filename = str(tmp_path / "model.uai")
    fmap_query(cmodel, method="variable_elimination", write_uai_file=filename)
    loaded = load_model(filename)
    assert isinstance(loaded, DiscreteMarkovNetwork)
    assert len(loaded.nodes) == len(repn.ve_model.nodes)
    assert len(loaded.factors) == len(repn.ve_model.factors)


def _brute_force(pgm, constraint, evidence=None):
    """The constrained MAP assignment of a small MN, by enumeration."""
    import itertools

    from conin.algorithms.scoring import log_potential

    evidence = evidence or {}
    nodes = list(pgm.nodes)
    best, best_score = None, None
    for values in itertools.product(*(pgm.states[n] for n in nodes)):
        a = dict(zip(nodes, values))
        if any(a[k] != v for k, v in evidence.items()) or not constraint.func(a):
            continue
        score = log_potential(pgm, a)
        if best is None or score > best_score:
            best, best_score = a, score
    return best


def test_constrained_mn_keeps_user_evidence():
    """Regression: the ConstrainedMN overload replaced the user evidence with {}."""
    pgm = mex.abc_mn()
    con = _abc_all_different()
    cmodel = ConstrainedGraphicalModel(pgm, con)
    # The constrained optimum without evidence is A=0, B=2, C=1, so B=0 is
    # a real restriction (the old code ignored it and returned B=2).
    expected = _brute_force(pgm, con, {"B": 0})
    assert expected["B"] == 0
    results = fmap_query(cmodel, method="variable_elimination", evidence={"B": 0})
    # The evidence is not in the solution (as without constraints) ...
    assert results.solution.states == {k: v for k, v in expected.items() if k != "B"}
    # ... unless solution_with_evidence is set.
    results = fmap_query(
        cmodel,
        method="variable_elimination",
        evidence={"B": 0},
        solution_with_evidence=True,
    )
    assert results.solution.states == expected


def test_constrained_mn_does_not_force_a_scope_node_to_one():
    """Regression: the MN factor oracle fixed the last scope node to 1 as evidence."""

    # With the old code, C (the last scope node) was fixed to 1, so a
    # constraint that requires C == 0 was infeasible.
    @oracle_constraint_fn(nodes=["A", "B", "C"])
    def c_is_zero(states):
        return states["C"] == 0

    pgm = mex.abc_mn()
    cmodel = ConstrainedGraphicalModel(pgm, c_is_zero)
    results = fmap_query(cmodel, method="variable_elimination")
    assert results.solution.states == _brute_force(pgm, c_is_zero)
    assert results.solution.states["C"] == 0


def test_constrained_mn_partial_query_has_only_the_query_variables():
    """The result has only the query variables (no forced scope node)."""
    cmodel = in_family(mex.abc_all_different_mn(), "factor_oracle")
    results = fmap_query(cmodel, method="variable_elimination", variables=["A", "B"])
    assert set(results.solution.states) == {"A", "B"}


@pytest.mark.parametrize("example", [mex.abc_mn, mex.abc_ranked_mn])
def test_constrained_mn_matches_brute_force(example):
    pgm = example()
    con = _abc_all_different()
    results = fmap_query(
        ConstrainedGraphicalModel(pgm, con), method="variable_elimination"
    )
    assert results.solution.states == _brute_force(pgm, con)


def test_fmap_query_infers_states_from_dict_factors():
    # The states of B come from the factors (inference raised KeyError when
    # they were missing).
    mn = DiscreteMarkovNetwork(
        factors=[
            DiscreteFactor(nodes=["A"], values={1: 2.0, 0: 1.0}),
            DiscreteFactor(nodes=["A", "B"], values={(0, "x"): 1.0, (1, "y"): 2.0}),
        ]
    )
    results = fmap_query(mn, method="variable_elimination")
    assert results.solution.states == {"A": 1, "B": "y"}

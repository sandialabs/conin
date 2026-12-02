import pytest
from math import log
import pyomo.environ as pyo
import pyomo.opt

from conin.constrained_models import ConstrainedGraphicalModel
from conin.algorithms.inference.pyomo import solve_pyomo_map_query_model
from conin.representations.pyomo.common import _create_pyomo_map_query_model
from conin.representations.pyomo.factor_repn import (
    extract_factor_representation,
    State,
)

from conin.examples import markov_network as examples

mip_solver = pyomo.opt.check_available_solvers("gurobi", "highs", "glpk")
mip_solver = mip_solver[0] if mip_solver else None


@pytest.mark.skipif(not mip_solver, reason="No mip solver installed")
def test_example6():
    """
    See Obbens, p.18

    Non-uniform weights are applied to the A_B factors to remove a degeneracy w.r.t. the
    value of variable A.
    """
    S = {"A": [State(0), State(1)], "B": [State(0), State(1)]}

    J = {"A": [0, 1], "B": [0, 1], "A_B": [0, 1, 2, 3]}

    v = {
        ("A", 0, "A"): State(0),
        ("A", 1, "A"): State(1),
        ("B", 0, "B"): State(0),
        ("B", 1, "B"): State(1),
        ("A_B", 0, "A"): State(0),
        ("A_B", 0, "B"): State(0),
        ("A_B", 1, "A"): State(0),
        ("A_B", 1, "B"): State(1),
        ("A_B", 2, "A"): State(1),
        ("A_B", 2, "B"): State(0),
        ("A_B", 3, "A"): State(1),
        ("A_B", 3, "B"): State(1),
    }

    w = {
        ("A", 0): -log(2),
        ("A", 1): -log(2),
        ("B", 0): -log(3),
        ("B", 1): log(2 / 3),
        ("A_B", 0): -log(6),
        ("A_B", 1): -log(2),
        ("A_B", 2): -log(6),
        ("A_B", 3): -log(6),
    }

    model = _create_pyomo_map_query_model(S=S, J=J, v=v, w=w)
    results = solve_pyomo_map_query_model(model, solver=mip_solver)
    assert results.solution.states == {"A": 0, "B": 1}

    pgm = examples.example6().pgm
    S_, J_, v_, w_ = extract_factor_representation(pgm)
    assert S == S_
    assert J == J_
    assert v == v_
    assert w == w_
    model = ConstrainedGraphicalModel(pgm).representation("pyomo").create_model()
    results = solve_pyomo_map_query_model(model, solver=mip_solver)
    assert results.solution.states == {"A": 0, "B": 1}


@pytest.mark.skipif(not mip_solver, reason="No mip solver installed")
def test_ABC():
    """
    Three variables with pair-wise interactions.

    The interactions have equal weights, so the MAP solution is defined by the weights for the
    factors that describe the individual variables.

    The MAP solution is A:2, B:2, C:1.
    """
    S = {
        "A": [State(0), State(1), State(2)],
        "B": [State(0), State(1), State(2)],
        "C": [State(0), State(1), State(2)],
    }

    J = {
        "A": [0, 1, 2],
        "B": [0, 1, 2],
        "C": [0, 1, 2],
        "A_B": [0, 1, 2, 3, 4, 5, 6, 7, 8],
        "B_C": [0, 1, 2, 3, 4, 5, 6, 7, 8],
        "A_C": [0, 1, 2, 3, 4, 5, 6, 7, 8],
    }

    v = {
        ("A", 0, "A"): State(0),
        ("A", 1, "A"): State(1),
        ("A", 2, "A"): State(2),
        ("B", 0, "B"): State(0),
        ("B", 1, "B"): State(1),
        ("B", 2, "B"): State(2),
        ("C", 0, "C"): State(0),
        ("C", 1, "C"): State(1),
        ("C", 2, "C"): State(2),
        ("A_B", 0, "A"): State(0),
        ("A_B", 0, "B"): State(0),
        ("A_B", 1, "A"): State(0),
        ("A_B", 1, "B"): State(1),
        ("A_B", 2, "A"): State(0),
        ("A_B", 2, "B"): State(2),
        ("A_B", 3, "A"): State(1),
        ("A_B", 3, "B"): State(0),
        ("A_B", 4, "A"): State(1),
        ("A_B", 4, "B"): State(1),
        ("A_B", 5, "A"): State(1),
        ("A_B", 5, "B"): State(2),
        ("A_B", 6, "A"): State(2),
        ("A_B", 6, "B"): State(0),
        ("A_B", 7, "A"): State(2),
        ("A_B", 7, "B"): State(1),
        ("A_B", 8, "A"): State(2),
        ("A_B", 8, "B"): State(2),
        ("B_C", 0, "B"): State(0),
        ("B_C", 0, "C"): State(0),
        ("B_C", 1, "B"): State(0),
        ("B_C", 1, "C"): State(1),
        ("B_C", 2, "B"): State(0),
        ("B_C", 2, "C"): State(2),
        ("B_C", 3, "B"): State(1),
        ("B_C", 3, "C"): State(0),
        ("B_C", 4, "B"): State(1),
        ("B_C", 4, "C"): State(1),
        ("B_C", 5, "B"): State(1),
        ("B_C", 5, "C"): State(2),
        ("B_C", 6, "B"): State(2),
        ("B_C", 6, "C"): State(0),
        ("B_C", 7, "B"): State(2),
        ("B_C", 7, "C"): State(1),
        ("B_C", 8, "B"): State(2),
        ("B_C", 8, "C"): State(2),
        ("A_C", 0, "A"): State(0),
        ("A_C", 0, "C"): State(0),
        ("A_C", 1, "A"): State(0),
        ("A_C", 1, "C"): State(1),
        ("A_C", 2, "A"): State(0),
        ("A_C", 2, "C"): State(2),
        ("A_C", 3, "A"): State(1),
        ("A_C", 3, "C"): State(0),
        ("A_C", 4, "A"): State(1),
        ("A_C", 4, "C"): State(1),
        ("A_C", 5, "A"): State(1),
        ("A_C", 5, "C"): State(2),
        ("A_C", 6, "A"): State(2),
        ("A_C", 6, "C"): State(0),
        ("A_C", 7, "A"): State(2),
        ("A_C", 7, "C"): State(1),
        ("A_C", 8, "A"): State(2),
        ("A_C", 8, "C"): State(2),
    }

    w = {
        ("A", 0): -log(4),
        ("A", 1): -log(4),
        ("A", 2): -log(2),
        ("B", 0): -log(5),
        ("B", 1): -log(5),
        ("B", 2): log(3 / 5),
        ("C", 0): -log(4),
        ("C", 1): -log(2),
        ("C", 2): -log(4),
        ("A_B", 0): -log(9),
        ("A_B", 1): -log(9),
        ("A_B", 2): -log(9),
        ("A_B", 3): -log(9),
        ("A_B", 4): -log(9),
        ("A_B", 5): -log(9),
        ("A_B", 6): -log(9),
        ("A_B", 7): -log(9),
        ("A_B", 8): -log(9),
        ("B_C", 0): -log(9),
        ("B_C", 1): -log(9),
        ("B_C", 2): -log(9),
        ("B_C", 3): -log(9),
        ("B_C", 4): -log(9),
        ("B_C", 5): -log(9),
        ("B_C", 6): -log(9),
        ("B_C", 7): -log(9),
        ("B_C", 8): -log(9),
        ("A_C", 0): -log(9),
        ("A_C", 1): -log(9),
        ("A_C", 2): -log(9),
        ("A_C", 3): -log(9),
        ("A_C", 4): -log(9),
        ("A_C", 5): -log(9),
        ("A_C", 6): -log(9),
        ("A_C", 7): -log(9),
        ("A_C", 8): -log(9),
    }

    model = _create_pyomo_map_query_model(S=S, J=J, v=v, w=w)
    results = solve_pyomo_map_query_model(model, solver=mip_solver)
    assert results.solution.states == {"A": 2, "B": 2, "C": 1}

    pgm = examples.ABC().pgm
    S_, J_, v_, w_ = extract_factor_representation(pgm)
    assert S == S_
    assert J == J_
    assert v == v_
    assert w == w_


@pytest.mark.skipif(not mip_solver, reason="No mip solver installed")
def test_ABC_constrained():
    """
    Three variables with pair-wise interactions.

    The interactions have equal weights.  The unconstrained MAP solution is A:2, B:2, C:1.
    However, we include a constraint that excludes variable assignments to values that are equal.

    The constrained MAP solution is A:0, B:2, C:1.
    """
    S = {
        "A": [State(0), State(1), State(2)],
        "B": [State(0), State(1), State(2)],
        "C": [State(0), State(1), State(2)],
    }

    J = {
        "A": [0, 1, 2],
        "B": [0, 1, 2],
        "C": [0, 1, 2],
        "A_B": [0, 1, 2, 3, 4, 5, 6, 7, 8],
        "B_C": [0, 1, 2, 3, 4, 5, 6, 7, 8],
        "A_C": [0, 1, 2, 3, 4, 5, 6, 7, 8],
    }

    v = {
        ("A", 0, "A"): State(0),
        ("A", 1, "A"): State(1),
        ("A", 2, "A"): State(2),
        ("B", 0, "B"): State(0),
        ("B", 1, "B"): State(1),
        ("B", 2, "B"): State(2),
        ("C", 0, "C"): State(0),
        ("C", 1, "C"): State(1),
        ("C", 2, "C"): State(2),
        ("A_B", 0, "A"): State(0),
        ("A_B", 0, "B"): State(0),
        ("A_B", 1, "A"): State(0),
        ("A_B", 1, "B"): State(1),
        ("A_B", 2, "A"): State(0),
        ("A_B", 2, "B"): State(2),
        ("A_B", 3, "A"): State(1),
        ("A_B", 3, "B"): State(0),
        ("A_B", 4, "A"): State(1),
        ("A_B", 4, "B"): State(1),
        ("A_B", 5, "A"): State(1),
        ("A_B", 5, "B"): State(2),
        ("A_B", 6, "A"): State(2),
        ("A_B", 6, "B"): State(0),
        ("A_B", 7, "A"): State(2),
        ("A_B", 7, "B"): State(1),
        ("A_B", 8, "A"): State(2),
        ("A_B", 8, "B"): State(2),
        ("B_C", 0, "B"): State(0),
        ("B_C", 0, "C"): State(0),
        ("B_C", 1, "B"): State(0),
        ("B_C", 1, "C"): State(1),
        ("B_C", 2, "B"): State(0),
        ("B_C", 2, "C"): State(2),
        ("B_C", 3, "B"): State(1),
        ("B_C", 3, "C"): State(0),
        ("B_C", 4, "B"): State(1),
        ("B_C", 4, "C"): State(1),
        ("B_C", 5, "B"): State(1),
        ("B_C", 5, "C"): State(2),
        ("B_C", 6, "B"): State(2),
        ("B_C", 6, "C"): State(0),
        ("B_C", 7, "B"): State(2),
        ("B_C", 7, "C"): State(1),
        ("B_C", 8, "B"): State(2),
        ("B_C", 8, "C"): State(2),
        ("A_C", 0, "A"): State(0),
        ("A_C", 0, "C"): State(0),
        ("A_C", 1, "A"): State(0),
        ("A_C", 1, "C"): State(1),
        ("A_C", 2, "A"): State(0),
        ("A_C", 2, "C"): State(2),
        ("A_C", 3, "A"): State(1),
        ("A_C", 3, "C"): State(0),
        ("A_C", 4, "A"): State(1),
        ("A_C", 4, "C"): State(1),
        ("A_C", 5, "A"): State(1),
        ("A_C", 5, "C"): State(2),
        ("A_C", 6, "A"): State(2),
        ("A_C", 6, "C"): State(0),
        ("A_C", 7, "A"): State(2),
        ("A_C", 7, "C"): State(1),
        ("A_C", 8, "A"): State(2),
        ("A_C", 8, "C"): State(2),
    }

    w = {
        ("A", 0): -log(4),
        ("A", 1): -log(4),
        ("A", 2): -log(2),
        ("B", 0): -log(5),
        ("B", 1): -log(5),
        ("B", 2): log(3 / 5),
        ("C", 0): -log(4),
        ("C", 1): -log(2),
        ("C", 2): -log(4),
        ("A_B", 0): -log(9),
        ("A_B", 1): -log(9),
        ("A_B", 2): -log(9),
        ("A_B", 3): -log(9),
        ("A_B", 4): -log(9),
        ("A_B", 5): -log(9),
        ("A_B", 6): -log(9),
        ("A_B", 7): -log(9),
        ("A_B", 8): -log(9),
        ("B_C", 0): -log(9),
        ("B_C", 1): -log(9),
        ("B_C", 2): -log(9),
        ("B_C", 3): -log(9),
        ("B_C", 4): -log(9),
        ("B_C", 5): -log(9),
        ("B_C", 6): -log(9),
        ("B_C", 7): -log(9),
        ("B_C", 8): -log(9),
        ("A_C", 0): -log(9),
        ("A_C", 1): -log(9),
        ("A_C", 2): -log(9),
        ("A_C", 3): -log(9),
        ("A_C", 4): -log(9),
        ("A_C", 5): -log(9),
        ("A_C", 6): -log(9),
        ("A_C", 7): -log(9),
        ("A_C", 8): -log(9),
    }

    model = _create_pyomo_map_query_model(S=S, J=J, v=v, w=w)

    # Constrain the inference to ensure that all variables have different
    # values
    def diff_(M, s):
        s = State(s)
        return M.x["A", s] + M.x["B", s] + M.x["C", s] <= 1

    model.diff = pyo.Constraint([0, 1, 2], rule=diff_)

    results = solve_pyomo_map_query_model(model, solver=mip_solver)
    assert results.solution.states == {"A": 0, "B": 2, "C": 1}

    # Double-check that we can extract the right factor representation
    cpgm = examples.ABC_constrained_pyomo().pgm
    S_, J_, v_, w_ = extract_factor_representation(cpgm.model)
    assert S == S_
    assert J == J_
    assert v == v_
    assert w == w_


#
# Internal name clashes are rejected
#


def _two_node_MN(a, b):
    from conin.graphical_models import DiscreteFactor, DiscreteMarkovNetwork

    return DiscreteMarkovNetwork(
        states={a: [0, 1], b: [0, 1]},
        factors=[DiscreteFactor(nodes=[a, b], values=[1, 2, 3, 4])],
    )


@pytest.mark.parametrize(
    "a, b",
    [
        ("Z_0", ("Z", 0)),
        (("A_B", 1), ("A", "B_1")),
        ("X", ("X",)),
    ],
)
def test_variable_name_clash_raises(a, b):
    from conin.exceptions import InvalidInputError

    with pytest.raises(InvalidInputError, match="internal variable name"):
        ConstrainedGraphicalModel(_two_node_MN(a, b)).representation("pyomo")


def test_factor_name_clash_raises():
    from conin.exceptions import InvalidInputError
    from conin.graphical_models import DiscreteFactor, DiscreteMarkovNetwork

    # Factors over {A_B, C} and {A, B_C} both get the internal name "A_B_C"
    pgm = DiscreteMarkovNetwork(
        states={n: [0, 1] for n in ["A", "A_B", "B_C", "C"]},
        factors=[
            DiscreteFactor(nodes=["A_B", "C"], values=[1, 2, 3, 4]),
            DiscreteFactor(nodes=["A", "B_C"], values=[1, 2, 3, 4]),
        ],
    )
    with pytest.raises(InvalidInputError, match="internal name 'A_B_C'"):
        extract_factor_representation(pgm)


# ---------------------------------------------------------------------
# The helpers that build the IP's factor representation
# ---------------------------------------------------------------------


def test_tuple_var_index_map():
    from conin.representations.pyomo.factor_repn import tuple_var_index_map

    assert tuple_var_index_map({"A": [0, 1], "B": [0]}) is None
    assert tuple_var_index_map({("A", 0): [0], ("A", 1): [0], "B": [0]}) == {
        ("A", 0): "A_0",
        ("A", 1): "A_1",
        "B": "B",
    }


def test_skeleton_mn_of_bn_has_one_factor_per_cpd():
    from conin.examples.bayesian_network import cancer1_BN
    from conin.representations.pyomo.factor_repn import skeleton_mn_of_bn

    bn = cancer1_BN().pgm
    mn = skeleton_mn_of_bn(bn)
    assert mn.states == bn.states
    assert len(mn.factors) == len(bn.cpds)
    assert [list(f.nodes) for f in mn.factors] == [
        list(cpd.parents or []) + [cpd.node] for cpd in bn.cpds
    ]


def test_factor_representation_of_mn_matches_the_extracted_one():
    from conin.representations.pyomo.factor_repn import factor_representation_of_mn

    pgm = examples.ABC().pgm
    S, J, v, w, var_index_map = factor_representation_of_mn(pgm)
    assert var_index_map is None
    assert (S, J, v, w) == extract_factor_representation(pgm)


def test_factor_representation_of_mn_maps_tuple_nodes():
    from conin.graphical_models import DiscreteFactor, DiscreteMarkovNetwork
    from conin.representations.pyomo.factor_repn import factor_representation_of_mn

    pgm = DiscreteMarkovNetwork(
        states={("A", 0): [0, 1], ("A", 1): [0, 1]},
        factors=[DiscreteFactor(nodes=[("A", 0), ("A", 1)], values=[1, 2, 3, 4])],
    )
    S, J, v, w, var_index_map = factor_representation_of_mn(pgm)
    assert var_index_map == {("A", 0): "A_0", ("A", 1): "A_1"}
    assert set(S) == {"A_0", "A_1"}
    assert {r for (_, _, r) in v} == {"A_0", "A_1"}
    # w is the log of the normalised factor values
    assert sorted(w.values()) == pytest.approx([log(k / 10) for k in [1, 2, 3, 4]])


def _two_factors_over_a():
    from conin.graphical_models import DiscreteFactor, DiscreteMarkovNetwork

    return DiscreteMarkovNetwork(
        states={"A": [0, 1], "B": [0, 1]},
        factors=[
            DiscreteFactor(nodes=["A"], values=[0.9, 0.1]),
            DiscreteFactor(nodes=["A"], values=[0.4, 0.6]),
            DiscreteFactor(nodes=["A", "B"], values=[1, 2, 2, 1]),
        ],
    )


def test_factors_over_the_same_nodes_keep_their_rows():
    # The second factor over A overwrote the first one's rows.
    S, J, v, w = extract_factor_representation(_two_factors_over_a())
    assert sorted(J) == ["A", "A#2", "A_B"]
    assert [w["A", j] for j in J["A"]] == pytest.approx([log(0.9), log(0.1)])
    assert [w["A#2", j] for j in J["A#2"]] == pytest.approx([log(0.4), log(0.6)])
    assert v["A#2", 1, "A"] == State(1)


@pytest.mark.skipif(not mip_solver, reason="No mip solver installed")
def test_factors_over_the_same_nodes_map_query():
    # The integer program returned {"A": 1, "B": 0} (log-potential -2.12).
    from conin.algorithms.inference import map_query

    results = map_query(_two_factors_over_a(), method="integer_program")
    assert results.solution.states == {"A": 0, "B": 1}

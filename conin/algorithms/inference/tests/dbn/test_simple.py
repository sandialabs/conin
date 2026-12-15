import pyomo.opt
import pytest

from conin.examples.tests.expected import expected_states
from conin.util import try_import

from conin.examples import dynamic_bayesian_network as examples
from conin.algorithms.inference import map_query

with try_import() as pytoulbar2_available:
    import pytoulbar2  # noqa: F401

mip_solver = pyomo.opt.check_available_solvers("gurobi", "highs", "glpk")
mip_solver = mip_solver[0] if mip_solver else None


skipif_no_mip_solver = pytest.mark.skipif(
    not mip_solver, reason="No mip solver installed"
)
skipif_toulbar2_not_available = pytest.mark.skipif(
    not pytoulbar2_available, reason="pytoulbar2 not installed"
)


# ===============================================================================
#
# Pyomo tests
#
# ===============================================================================

#
# simple0
#


@skipif_no_mip_solver
def test_simple0_DDBN_mip():
    example = examples.simple0_dbn()
    results = map_query(example, method="integer_program", solver=mip_solver)
    assert results.solution.states == expected_states("simple0_dbn")


#
# simple1
#


@skipif_no_mip_solver
def test_simple1_DDBN_mip():
    example = examples.simple1_dbn()
    results = map_query(example, method="integer_program", solver=mip_solver)
    assert results.solution.states == expected_states("simple1_dbn")


@skipif_no_mip_solver
def test2_simple1_DDBN_mip():
    example = examples.simple1_dbn()
    q = {
        ("A", 1): 0,
        ("B", 0): 0,
        ("B", 1): 1,
    }

    results = map_query(
        example, method="integer_program", solver=mip_solver, evidence={("A", 0): 1}
    )
    assert q == results.solution.states


@skipif_no_mip_solver
def test_simple1_DDBN_constrained_pyomo():
    example = examples.simple1_steady_dbn(family="pyomo")
    results = map_query(example, method="integer_program", solver=mip_solver)
    assert results.solution.states == expected_states("simple1_steady_dbn")


# ===============================================================================
#
# Toulbar2 tests
#
# ===============================================================================

#
# simple0
#


@skipif_toulbar2_not_available
def test_simple0_DDBN_toulbar2():
    example = examples.simple0_dbn()
    results = map_query(example, method="toulbar2")
    assert results.solution.states == expected_states("simple0_dbn")


#
# simple1
#


@skipif_toulbar2_not_available
def test_simple1_toulbar2():
    example = examples.simple1_dbn()
    results = map_query(example, method="toulbar2")
    assert results.solution.states == expected_states("simple1_dbn")


@skipif_toulbar2_not_available
def test2_simple1_DDBN_toulbar2():
    example = examples.simple1_dbn()
    q = {
        ("A", 1): 0,
        ("B", 0): 0,
        ("B", 1): 1,
    }

    results = map_query(example, method="toulbar2", evidence={("A", 0): 1})
    assert q == results.solution.states


@skipif_toulbar2_not_available
def test_simple1_DDBN_constrained_toulbar2():
    example = examples.simple1_steady_dbn(family="toulbar2")
    results = map_query(example, method="toulbar2")
    assert results.solution.states == expected_states("simple1_steady_dbn")


#
# Mixed static and dynamic nodes
#


def _static_and_dynamic_DDBN():
    """A DBN with a static node ``S`` that is a parent of the dynamic node ``Z``.

    Unrolling it gives a Bayesian network whose nodes mix plain names
    (``"S"``) and tuples (``("Z", t)``).
    """
    from conin.graphical_models import (
        DiscreteCPD,
        DynamicDiscreteBayesianNetwork,
        TimeIndex,
    )

    t = TimeIndex()
    s_cpd = DiscreteCPD(node="S", values=[0.4, 0.6])
    z_start_cpd = DiscreteCPD(
        node=("Z", 0), parents=["S"], values={0: [0.9, 0.1], 1: [0.2, 0.8]}
    )
    z_trans_cpd = DiscreteCPD(
        node=("Z", t),
        parents=[("Z", t - 1)],
        values={0: [0.7, 0.3], 1: [0.1, 0.9]},
    )
    pgm = DynamicDiscreteBayesianNetwork(
        states={"S": [0, 1]},
        dynamic_states={"Z": [0, 1]},
        cpds=[s_cpd, z_start_cpd, z_trans_cpd],
        t=t,
    )
    # MAP by enumeration: S=1, Z0=1, Z1=1 has probability 0.6*0.8*0.9 = 0.432
    return pgm, {"S": 1, ("Z", 0): 1, ("Z", 1): 1}


@skipif_no_mip_solver
def test_static_and_dynamic_DDBN_mip():
    pgm, expected = _static_and_dynamic_DDBN()
    results = map_query(pgm, method="integer_program", solver=mip_solver)
    assert results.solution.states == expected


@skipif_toulbar2_not_available
def test_static_and_dynamic_DDBN_toulbar2():
    pgm, expected = _static_and_dynamic_DDBN()
    results = map_query(pgm, method="toulbar2")
    assert results.solution.states == expected

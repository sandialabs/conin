import pytest

from conin.config import default_mip_solver
from conin.examples.tests.expected import expected_states
from conin.util import try_import
from conin.examples import bayesian_network as examples


from conin.algorithms.map.full_map import fmap_query
from conin.tests.optional import needs_mip

with try_import() as pytoulbar2_available:
    import pytoulbar2  # noqa: F401

mip_solver = default_mip_solver


skipif_toulbar2_not_available = pytest.mark.skipif(
    not pytoulbar2_available, reason="pytoulbar2 not installed"
)


# ===============================================================================
#
# Pyomo tests
#
# ===============================================================================


@needs_mip
def test1_simple1_BN_mip():
    """
    A -> B

    Solve with mip
    """
    example = examples.simple1_bn()
    q = expected_states("simple1_bn")

    results = fmap_query(example, method="integer_program", solver=mip_solver)
    assert q == results.solution.states


@needs_mip
def test2_simple1_BN_mip():
    """
    A -> B, with evidence for A

    Solve with mip
    """
    example = examples.simple1_bn()
    q = {"B": 0}

    results = fmap_query(
        example, method="integer_program", solver=mip_solver, evidence={"A": 1}
    )
    assert q == results.solution.states


# ===============================================================================
#
# Toulbar2 tests
#
# ===============================================================================


@skipif_toulbar2_not_available
def test1_simple1_BN_toulbar2():
    """
    A -> B

    Solve with toulbar2
    """
    example = examples.simple1_bn()
    q = expected_states("simple1_bn")

    results = fmap_query(example, method="toulbar2")
    assert q == results.solution.states


@skipif_toulbar2_not_available
def test2_simple1_BN_toulbar2():
    """
    A -> B, with evidence for A

    Solve with toulbar2
    """
    example = examples.simple1_bn()
    q = {"B": 0}

    results = fmap_query(example, method="toulbar2", evidence={"A": 1})
    assert q == results.solution.states

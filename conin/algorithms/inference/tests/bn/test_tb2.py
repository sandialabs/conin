import pytest

from conin.config import default_mip_solver
from conin.examples.tests.expected import expected_states
from conin.util import try_import
from conin.examples import bayesian_network as examples
from conin.algorithms.inference import map_query

with try_import() as pytoulbar2_available:
    import pytoulbar2  # noqa: F401

mip_solver = default_mip_solver


skipif_no_mip_solvers = pytest.mark.skipif(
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


@skipif_no_mip_solvers
def test_tb2_bn_mip():
    example = examples.tb2_bn()
    q = expected_states("tb2_bn")
    results = map_query(example, method="integer_program", solver=mip_solver)
    assert q == results.solution.states


# ===============================================================================
#
# Toulbar2 tests
#
# ===============================================================================


@skipif_toulbar2_not_available
def test_tb2_bn_toulbar2():
    example = examples.tb2_bn()
    q = expected_states("tb2_bn")
    results = map_query(example, method="toulbar2")
    assert q == results.solution.states

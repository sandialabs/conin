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


# ===============================================================================
#
# pyomo DBDA_51 tests
#
# ===============================================================================


@needs_mip
def test_dbda_5_1_bn_pyomo():
    example = examples.dbda_5_1_bn()
    results = fmap_query(example, method="integer_program", solver=mip_solver)
    assert results.solution.states == expected_states("dbda_5_1_bn")


# ===============================================================================
#
# toulbar2 DBDA_51 tests
#
# ===============================================================================


@pytest.mark.skipif(not pytoulbar2_available, reason="pytoulbar2 not installed")
def test_dbda_5_1_bn_toulbar2():
    example = examples.dbda_5_1_bn()
    results = fmap_query(example, method="toulbar2")
    assert results.solution.states == expected_states("dbda_5_1_bn")

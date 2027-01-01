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
# MIP tests for holmes_bn example
#
# ===============================================================================

# TODO: Add tests with evidence.


@needs_mip
def test_holmes_bn_pyomo():
    example = examples.holmes_bn()
    evidence = None
    q = expected_states("holmes_bn")

    results = fmap_query(
        example,
        method="integer_program",
        evidence=evidence,
        solver=mip_solver,
    )
    assert q == results.solution.states


# ===============================================================================
#
# toulbar2 tests for holmes_bn example
#
# ===============================================================================


@pytest.mark.skipif(not pytoulbar2_available, reason="pytoulbar2 not installed")
def test_holmes_bn_toulbar2():
    example = examples.holmes_bn()
    evidence = None

    results = fmap_query(
        example,
        method="toulbar2",
        evidence=evidence,
    )
    assert results.solution.states == expected_states("holmes_bn")

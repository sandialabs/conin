import pytest

from conin.config import default_mip_solver
from conin.examples.tests.expected import expected_states
from conin.util import try_import

from conin.examples import bayesian_network as examples
from conin.algorithms.full_map import fmap_query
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
    variables = None
    evidence = None
    q = expected_states("holmes_bn")

    results = fmap_query(
        example,
        method="integer_program",
        variables=variables,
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
    variables = None
    evidence = None

    results = fmap_query(
        example,
        method="toulbar2",
        variables=variables,
        evidence=evidence,
    )
    assert results.solution.states == expected_states("holmes_bn")


# ===============================================================================
#
# Partial MAP queries with variable elimination
#
# ===============================================================================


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
def test_holmes_bn_variable_elimination(variables, evidence, expected):
    results = fmap_query(
        examples.holmes_bn(),
        method="variable_elimination",
        variables=variables,
        evidence=evidence,
    )
    assert results.solution.states == expected

"""Every example in conin.examples builds a valid model, in every family.

That the examples solve to the solutions in their docstrings is a MAP query
test (``conin/algorithms/inference/tests/test_map_query_examples.py``).
"""

import pytest

from conin.constrained_models import ConstrainedGraphicalModel
from conin.examples import families
from conin.examples.markov_network import abc_all_different_mn, abc_mn
from conin.exceptions import InvalidInputError
from conin.graphical_models import GraphicalModel

from .builders import build, example_cases


@pytest.mark.parametrize("builder,family", example_cases())
def test_example_builds(builder, family):
    model = build(builder, family)
    if family is None:
        assert isinstance(model, GraphicalModel)
    else:
        assert isinstance(model, ConstrainedGraphicalModel)
        assert model.constraint_family == family
        assert builder.__doc__ and family in builder.__doc__


@pytest.mark.parametrize("builder,family", example_cases())
def test_example_has_a_docstring(builder, family):
    assert builder.__doc__ and builder.__doc__.strip()


def test_unknown_family_is_rejected():
    with pytest.raises(InvalidInputError, match="families are 'pyomo'"):
        abc_all_different_mn(family="gurobi")


def test_families():
    assert families(abc_all_different_mn) == [
        "pyomo",
        "smoek",
        "toulbar2",
        "factor_oracle",
    ]
    with pytest.raises(TypeError):
        families(abc_mn)

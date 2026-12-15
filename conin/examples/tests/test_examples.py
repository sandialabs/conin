"""Every example in conin.examples builds a valid model.

The model examples return ``Munch(pgm=..., solutions=[MPESolution, ...])``;
their documented solutions are checked here to be assignments of the model's
nodes.  That the solutions are optimal is checked by the MAP query tests
(``conin/algorithms/inference/tests/test_map_query_examples.py``).
"""

import pytest

from conin.constrained_models import ConstrainedGraphicalModel
from conin.graphical_models import (
    DynamicDiscreteBayesianNetwork,
    GraphicalModel,
    HiddenMarkovModel,
)

from .builders import HMM_MODULE, builders, model_builders, skip_unless_available


def _base(pgm):
    return pgm.model if isinstance(pgm, ConstrainedGraphicalModel) else pgm


@pytest.mark.parametrize("builder", model_builders())
def test_model_example_builds(builder):
    skip_unless_available(builder.__name__)
    example = builder()
    assert isinstance(example.pgm, (GraphicalModel, ConstrainedGraphicalModel))
    assert example.solutions


@pytest.mark.parametrize("builder", model_builders())
def test_model_example_solutions_are_assignments(builder):
    skip_unless_available(builder.__name__)
    example = builder()
    model = _base(example.pgm)
    for solution in example.solutions:
        if solution.states is None:
            continue  # example6 documents no states
        for node, state in solution.states.items():
            assert state in model.states_of(node), (node, state)
        if not isinstance(model, DynamicDiscreteBayesianNetwork):
            # A DBN solution is over the unrolled nodes, so only a static
            # model's solutions name every node
            assert set(solution.states) == set(model.nodes)


@pytest.mark.parametrize("builder", builders(HMM_MODULE))
def test_hmm_example_builds(builder):
    skip_unless_available(builder.__name__)
    hmm = _base(builder())
    assert isinstance(hmm, HiddenMarkovModel)
    assert hmm.hidden_states and hmm.observable_states

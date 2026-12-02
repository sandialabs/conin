"""
The V() interface of smoek constraints (conin.constraints.smoek.decorators).
"""

import types

import pytest
from conin.util import try_import

with try_import() as smoek_available:
    import smoek  # noqa: F401

if not smoek_available:
    pytestmark = pytest.mark.skip(reason="Smoek not installed")


def test_v_builds_conin_var_nodes():
    from conin.constraints.smoek.bridge import ConinVarNode
    from conin.constraints.smoek.decorators import ConinV

    V = ConinV()
    var = V("A", 0)
    assert isinstance(var, ConinVarNode)
    assert (var.node, var.state, var.time) == ("A", 0, None)
    var = V("X", 5, 1)
    assert (var.node, var.state, var.time) == ("X", 1, 5)


@pytest.mark.parametrize("args", [(), ("A",), ("A", 0, 1, 2)])
def test_v_takes_two_or_three_arguments(args):
    from conin.constraints.smoek.decorators import ConinV

    with pytest.raises(
        TypeError, match=f"V\\(\\) takes 2 or 3 arguments, got {len(args)}"
    ):
        ConinV()(*args)


def test_constraint_sets_v_on_the_model():
    from conin import smoek_constraint_fn
    from conin.constraints.smoek.decorators import ConinV

    @smoek_constraint_fn()
    def at_most_one(model):
        return model.V("A", 0) + model.V("B", 1) <= 1

    model = types.SimpleNamespace()
    at_most_one(model, None)
    assert isinstance(model.V, ConinV)


def test_constraint_refuses_a_model_with_another_v():
    from conin import smoek_constraint_fn

    @smoek_constraint_fn()
    def at_most_one(model):
        return model.V("A", 0) + model.V("B", 1) <= 1  # pragma: no cover

    with pytest.raises(TypeError, match="Smoek constraints reserve the 'V' attribute"):
        at_most_one(types.SimpleNamespace(V=object()), None)

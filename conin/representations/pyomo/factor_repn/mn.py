"""The ``"pyomo"`` representation of a (constrained) Markov network."""

from collections.abc import Iterable
from typing import Any

from conin.constraints.base import Constraint
from conin.graphical_models import DiscreteMarkovNetwork
from conin.representations.base import ConstrainedModel, register_representation

from .extract import factor_representation_of_mn

from .common import PyomoFactorRepresentation


class PyomoMNRepresentation(PyomoFactorRepresentation):
    """Factor-repn IP of a constrained Markov network.

    Constraint functions see ``data = Munch(variables=..., evidence=...)``.
    """


def build_pyomo_mn_representation(
    mn: DiscreteMarkovNetwork,
    constraints: Iterable[Constraint] = (),
    *,
    data: Any = None,
) -> PyomoMNRepresentation:
    """Build the ``"pyomo"`` representation of a :class:`DiscreteMarkovNetwork`."""
    S, X, assignment, w, var_index_map = factor_representation_of_mn(mn)
    return PyomoMNRepresentation(
        S=S,
        X=X,
        assignment=assignment,
        w=w,
        var_index_map=var_index_map,
        pgm=mn,
        constraints=constraints,
        nodes=mn.nodes,
        data=data,
    )


@register_representation(
    "pyomo", DiscreteMarkovNetwork, families=(None, "pyomo", "smoek")
)
def _build(cmodel: ConstrainedModel) -> PyomoMNRepresentation:
    return build_pyomo_mn_representation(
        cmodel.model, cmodel.constraints, data=cmodel.data
    )

"""The ``"pyomo_strictly_feasible"`` representation of a (constrained) Markov network."""

from collections.abc import Iterable
from typing import Any

from conin.constraints.base import Constraint
from conin.graphical_models import DiscreteMarkovNetwork
from conin.representations.base import ConstrainedModel, register_representation

from ..factor_repn.extract import factor_representation_of_mn

from .common import PyomoStrictlyFeasibleFactorRepresentation


class PyomoStrictlyFeasibleMNRepresentation(PyomoStrictlyFeasibleFactorRepresentation):
    """Strictly feasible factor-repn IP of a constrained Markov network.

    Constraint functions see ``data = Munch(variables=..., evidence=...)``.
    """


def build_pyomo_strictly_feasible_mn_representation(
    mn: DiscreteMarkovNetwork,
    constraints: Iterable[Constraint] = (),
    *,
    data: Any = None,
) -> PyomoStrictlyFeasibleMNRepresentation:
    """Build the ``"pyomo_strictly_feasible"`` representation of a :class:`DiscreteMarkovNetwork`."""
    S, X, assignment, w, var_index_map = factor_representation_of_mn(mn)
    return PyomoStrictlyFeasibleMNRepresentation(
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
    "pyomo_strictly_feasible",
    DiscreteMarkovNetwork,
    families=(None, "pyomo", "smoek"),
)
def _build(cmodel: ConstrainedModel) -> PyomoStrictlyFeasibleMNRepresentation:
    return build_pyomo_strictly_feasible_mn_representation(
        cmodel.model, cmodel.constraints, data=cmodel.data
    )

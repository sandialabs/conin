"""The ``"pyomo_mmap_minlp"`` representation of a (constrained) Markov network."""

from collections.abc import Iterable
from typing import Any

from conin.constraints.base import Constraint
from conin.graphical_models import DiscreteMarkovNetwork
from conin.representations.base import ConstrainedModel, register_representation

from ..factor_repn.extract import factor_representation_of_mn

from .common import PyomoMMAPMINLPRepresentation


class PyomoMN_MMAP_MINLP_Representation(PyomoMMAPMINLPRepresentation):
    """Marginal MAP MINLP of a constrained Markov network.

    Constraint functions see ``data = Munch(variables=..., evidence=...)``.
    """


def build_pyomo_mn_mmap_minlp_representation(
    mn: DiscreteMarkovNetwork,
    constraints: Iterable[Constraint] = (),
    *,
    data: Any = None,
) -> PyomoMN_MMAP_MINLP_Representation:
    """Build the ``"pyomo_mmap_minlp"`` representation of a :class:`DiscreteMarkovNetwork`."""
    S, X, assignment, w, var_index_map = factor_representation_of_mn(mn)
    return PyomoMN_MMAP_MINLP_Representation(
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
    "pyomo_mmap_minlp", DiscreteMarkovNetwork, families=(None, "pyomo", "smoek")
)
def _build(cmodel: ConstrainedModel) -> PyomoMN_MMAP_MINLP_Representation:
    return build_pyomo_mn_mmap_minlp_representation(
        cmodel.model, cmodel.constraints, data=cmodel.data
    )

"""The ``"pyomo_mmap_minlp"`` representation of a (constrained) Bayesian network."""

from collections.abc import Callable, Iterable
from typing import Any

from conin.constraints.base import Constraint
from conin.graphical_models import DiscreteBayesianNetwork
from conin.representations.base import ConstrainedModel, register_representation

from ..factor_repn.extract import skeleton_mn_of_bn

from .common import PyomoMMAPMINLPRepresentation
from .mn import build_pyomo_mn_mmap_minlp_representation


class PyomoBN_MMAP_MINLP_Representation(PyomoMMAPMINLPRepresentation):
    """Marginal MAP MINLP of a constrained Bayesian network.

    The MINLP is built on the BN's Markov-network skeleton (one factor per CPD).
    Constraint functions see ``data = Munch(variables=..., evidence=...)``.
    """


def build_pyomo_bn_mmap_minlp_representation(
    bn: DiscreteBayesianNetwork,
    constraints: Iterable[Constraint] = (),
    *,
    cls: Callable[
        ..., PyomoMMAPMINLPRepresentation
    ] = PyomoBN_MMAP_MINLP_Representation,
    **kwds: Any,
) -> PyomoMMAPMINLPRepresentation:
    """Build a marginal MAP MINLP representation of a :class:`DiscreteBayesianNetwork`.

    It reuses the ``"pyomo_mmap_minlp"`` representation of the skeleton Markov network.
    ``kwds`` are passed to ``cls`` (``data``, and the structure fields of the
    DBN/HMM subclasses); ``pgm`` defaults to ``bn``.
    """
    base = build_pyomo_mn_mmap_minlp_representation(skeleton_mn_of_bn(bn))
    return cls(
        S=base.S,
        X=base.X,
        assignment=base.assignment,
        w=base.w,
        var_index_map=base.var_index_map,
        pgm=kwds.pop("pgm", bn),
        constraints=constraints,
        nodes=bn.nodes,
        **kwds,
    )


@register_representation(
    "pyomo_mmap_minlp", DiscreteBayesianNetwork, families=(None, "pyomo", "smoek")
)
def _build(cmodel: ConstrainedModel) -> PyomoMMAPMINLPRepresentation:
    return build_pyomo_bn_mmap_minlp_representation(
        cmodel.model, cmodel.constraints, data=cmodel.data
    )

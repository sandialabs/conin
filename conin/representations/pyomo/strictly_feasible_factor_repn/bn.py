"""The ``"pyomo_strictly_feasible"`` representation of a (constrained) Bayesian network."""

from collections.abc import Callable, Iterable
from typing import Any

from conin.constraints.base import Constraint
from conin.graphical_models import DiscreteBayesianNetwork
from conin.representations.base import ConstrainedModel, register_representation

from ..factor_repn.extract import skeleton_mn_of_bn

from .common import PyomoStrictlyFeasibleFactorRepresentation
from .mn import build_pyomo_strictly_feasible_mn_representation


class PyomoStrictlyFeasibleBNRepresentation(PyomoStrictlyFeasibleFactorRepresentation):
    """Strictly feasible factor-repn IP of a constrained Bayesian network.

    The IP is built on the BN's Markov-network skeleton (one factor per CPD).
    Constraint functions see ``data = Munch(variables=..., evidence=...)``.
    """


def build_pyomo_strictly_feasible_bn_representation(
    bn: DiscreteBayesianNetwork,
    constraints: Iterable[Constraint] = (),
    *,
    cls: Callable[
        ..., PyomoStrictlyFeasibleFactorRepresentation
    ] = PyomoStrictlyFeasibleBNRepresentation,
    **kwds: Any,
) -> PyomoStrictlyFeasibleFactorRepresentation:
    """Build a strictly feasible factor-repn IP representation of a :class:`DiscreteBayesianNetwork`.

    It reuses the ``"pyomo_strictly_feasible"`` representation of the skeleton
    Markov network.  ``kwds`` are passed to ``cls`` (``data``, and the
    structure fields of the DBN/HMM subclasses); ``pgm`` defaults to ``bn``.
    """
    base = build_pyomo_strictly_feasible_mn_representation(skeleton_mn_of_bn(bn))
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
    "pyomo_strictly_feasible",
    DiscreteBayesianNetwork,
    families=(None, "pyomo", "smoek"),
)
def _build(cmodel: ConstrainedModel) -> PyomoStrictlyFeasibleFactorRepresentation:
    return build_pyomo_strictly_feasible_bn_representation(
        cmodel.model, cmodel.constraints, data=cmodel.data
    )

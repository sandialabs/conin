"""The ``"pyomo_strictly_feasible"`` representation of a (constrained) dynamic Bayesian network."""

from collections.abc import Callable, Iterable
from typing import Any

from conin.constraints.base import Constraint
from conin.graphical_models import DynamicDiscreteBayesianNetwork, create_bn_from_dbn
from conin.representations.base import ConstrainedModel, register_representation
from conin.representations.unrolled import UnrolledDBNMixin, dbn_time_range

from .bn import build_pyomo_strictly_feasible_bn_representation
from .common import PyomoStrictlyFeasibleFactorRepresentation


class PyomoStrictlyFeasibleDBNRepresentation(
    UnrolledDBNMixin, PyomoStrictlyFeasibleFactorRepresentation
):
    """Strictly feasible factor-repn IP of a constrained DBN unrolled over ``start..stop``.

    Structure params: ``start`` and ``stop``.  Constraint
    functions see ``data = Munch(start, stop, variables, evidence, T)`` with
    ``T = list(range(start, stop + 1))``.  ``pgm`` is the unrolled BN.
    """


def build_pyomo_strictly_feasible_dbn_representation(
    dbn: DynamicDiscreteBayesianNetwork,
    constraints: Iterable[Constraint] = (),
    *,
    start: int,
    stop: int,
    # A class with the start and stop of UnrolledDBNMixin (the DBN or HMM one).
    cls: Callable[
        ..., PyomoStrictlyFeasibleFactorRepresentation
    ] = PyomoStrictlyFeasibleDBNRepresentation,
    **kwds: Any,
) -> PyomoStrictlyFeasibleFactorRepresentation:
    """Unroll ``dbn`` over ``start..stop`` and build its ``"pyomo_strictly_feasible"`` representation.

    ``kwds`` are passed to ``cls`` (the HMM subclass adds ``pgm`` and
    ``hidden_to_internal``).
    """
    bn = create_bn_from_dbn(dbn=dbn, start=start, stop=stop)
    return build_pyomo_strictly_feasible_bn_representation(
        bn, constraints, cls=cls, start=start, stop=stop, **kwds
    )


@register_representation(
    "pyomo_strictly_feasible",
    DynamicDiscreteBayesianNetwork,
    families=(None, "pyomo", "smoek"),
)
def _build(
    cmodel: ConstrainedModel, *, start: int = 0, stop: int | None = None
) -> PyomoStrictlyFeasibleFactorRepresentation:
    start, stop = dbn_time_range(start, stop)
    return build_pyomo_strictly_feasible_dbn_representation(
        cmodel.model, cmodel.constraints, start=start, stop=stop, data=cmodel.data
    )

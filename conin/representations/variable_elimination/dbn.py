"""The ``"variable_elimination"`` representation of a (constrained) dynamic Bayesian network."""

from collections.abc import Callable, Iterable
from typing import Any

from conin.constraints.base import Constraint
from conin.graphical_models import DynamicDiscreteBayesianNetwork, create_bn_from_dbn
from conin.representations.base import ConstrainedModel, register_representation
from conin.representations.unrolled import UnrolledDBNMixin, dbn_time_range

from .common import VariableEliminationRepresentation


class VariableEliminationDBNRepresentation(
    UnrolledDBNMixin, VariableEliminationRepresentation
):
    """Factor model of a constrained DBN unrolled over ``start..stop``.

    Structure params: ``start`` and ``stop``.  ``pgm`` is the unrolled BN;
    constraints are added as for a Bayesian network.  Constraint functions see
    ``data = Munch(start, stop, T)`` with ``T = list(range(start, stop + 1))``.
    """


def build_variable_elimination_dbn_representation(
    dbn: DynamicDiscreteBayesianNetwork,
    constraints: Iterable[Constraint] = (),
    *,
    start: int,
    stop: int,
    # A class with the start and stop of UnrolledDBNMixin (the DBN or HMM one).
    cls: Callable[..., VariableEliminationRepresentation] = (
        VariableEliminationDBNRepresentation
    ),
    **kwds: Any,
) -> VariableEliminationRepresentation:
    """Unroll ``dbn`` over ``start..stop`` and build its ``"variable_elimination"`` representation.

    ``kwds`` are passed to ``cls`` (``data``, and ``hidden_to_internal`` for
    the HMM subclass).
    """
    bn = create_bn_from_dbn(dbn=dbn, start=start, stop=stop)
    return cls(pgm=bn, constraints=constraints, start=start, stop=stop, **kwds)


@register_representation(
    "variable_elimination",
    DynamicDiscreteBayesianNetwork,
    families=(None, "factor_oracle", "smoek"),
)
def _build(
    cmodel: ConstrainedModel, *, start: int = 0, stop: int | None = None
) -> VariableEliminationRepresentation:
    start, stop = dbn_time_range(start, stop)
    return build_variable_elimination_dbn_representation(
        cmodel.model, cmodel.constraints, start=start, stop=stop, data=cmodel.data
    )

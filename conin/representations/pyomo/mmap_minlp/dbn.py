"""The ``"pyomo_mmap_minlp"`` representation of a (constrained) dynamic Bayesian network."""

from collections.abc import Callable, Iterable
from typing import Any

from conin.constraints.base import Constraint
from conin.graphical_models import DynamicDiscreteBayesianNetwork, create_bn_from_dbn
from conin.representations.base import ConstrainedModel, register_representation
from conin.representations.unrolled import UnrolledDBNMixin, dbn_time_range

from .bn import build_pyomo_bn_mmap_minlp_representation
from .common import PyomoMMAPMINLPRepresentation


class PyomoDBN_MMAP_MINLP_Representation(
    UnrolledDBNMixin, PyomoMMAPMINLPRepresentation
):
    """Marginal MAP MINLP of a constrained DBN unrolled over ``start..stop``.

    Structure params: ``start`` and ``stop``.  Constraint
    functions see ``data = Munch(start, stop, variables, evidence, T)`` with
    ``T = list(range(start, stop + 1))``.  ``pgm`` is the unrolled BN.
    """


def build_pyomo_dbn_mmap_minlp_representation(
    dbn: DynamicDiscreteBayesianNetwork,
    constraints: Iterable[Constraint] = (),
    *,
    start: int,
    stop: int,
    # A class with the start and stop of UnrolledDBNMixin (the DBN or HMM one).
    cls: Callable[
        ..., PyomoMMAPMINLPRepresentation
    ] = PyomoDBN_MMAP_MINLP_Representation,
    **kwds: Any,
) -> PyomoMMAPMINLPRepresentation:
    """Unroll ``dbn`` over ``start..stop`` and build its ``"pyomo_mmap_minlp"`` representation.

    ``kwds`` are passed to ``cls`` (the HMM subclass adds ``pgm`` and
    ``hidden_to_internal``).
    """
    bn = create_bn_from_dbn(dbn=dbn, start=start, stop=stop)
    return build_pyomo_bn_mmap_minlp_representation(
        bn, constraints, cls=cls, start=start, stop=stop, **kwds
    )


@register_representation(
    "pyomo_mmap_minlp",
    DynamicDiscreteBayesianNetwork,
    families=(None, "pyomo", "smoek"),
)
def _build(
    cmodel: ConstrainedModel, *, start: int = 0, stop: int | None = None
) -> PyomoMMAPMINLPRepresentation:
    start, stop = dbn_time_range(start, stop)
    return build_pyomo_dbn_mmap_minlp_representation(
        cmodel.model, cmodel.constraints, start=start, stop=stop, data=cmodel.data
    )

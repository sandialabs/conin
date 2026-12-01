"""The ``"variable_elimination"`` representation of a (constrained) HMM."""

from conin.graphical_models import HiddenMarkovModel, create_dbn_from_hmm
from conin.representations.base import ConstrainedModel, register_representation
from conin.representations.matvec import MatVecHMMRepresentation
from conin.representations.unrolled import UnrolledHMMMixin, hmm_time_range

from .common import VariableEliminationRepresentation
from .dbn import build_variable_elimination_dbn_representation


class VariableEliminationHMMRepresentation(
    UnrolledHMMMixin, VariableEliminationRepresentation
):
    """Factor model of a constrained HMM unrolled (as a DBN) over ``start..stop``.

    Structure params: ``start`` and ``stop``.  The hidden nodes are
    ``("H", t)`` and the observed nodes ``("E", t)``; evidence must be keyed by
    ``("E", t)``.  ``pgm`` is the unrolled BN.  Constraint functions see
    ``data = Munch(start, stop, T, hmm=Munch(hidden_to_internal))`` with
    ``T = list(range(start, stop + 1))``.
    """


@register_representation(
    "variable_elimination",
    HiddenMarkovModel,
    families=(None, "factor_oracle", "smoek"),
)
def _build(
    cmodel: ConstrainedModel, *, start: int = 0, stop: int | None = None
) -> VariableEliminationRepresentation:
    start, stop = hmm_time_range(start, stop)
    hmm = cmodel.model
    return build_variable_elimination_dbn_representation(
        create_dbn_from_hmm(hmm=hmm),
        cmodel.constraints,
        start=start,
        stop=stop,
        cls=VariableEliminationHMMRepresentation,
        hidden_to_internal=MatVecHMMRepresentation(hmm).hidden_to_internal,
        data=cmodel.data,
    )

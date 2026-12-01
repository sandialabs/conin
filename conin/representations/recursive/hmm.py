"""The ``"recursive"`` representation of a constrained HMM (used by recursive A*)."""

from typing import Any, cast

from conin.constraints.recursive import RecursiveConstraint
from conin.graphical_models import HiddenMarkovModel
from conin.representations.base import (
    ConstrainedModel,
    Representation,
    register_representation,
)


class RecursiveHMMRepresentation(Representation):
    """The recursive constraints of a constrained HMM, combined into one.

    The combined state is the tuple of the per-constraint states (``()``
    without constraints), and a state is (partially) feasible iff every
    constraint's state is.

    Attributes
    ----------
    model : HiddenMarkovModel
        The wrapped HMM.
    constraints : tuple of RecursiveConstraint
        The constraints of the constrained model.

    Notes
    -----
    The representation holds no per-query data, so one representation can
    serve several searches.
    """

    kind = "recursive"

    def __init__(self, cmodel: ConstrainedModel) -> None:
        self.model: HiddenMarkovModel = cmodel.model
        # The registry builds this only for constraints of the family "recursive".
        self.constraints = cast(tuple[RecursiveConstraint, ...], cmodel.constraints)

    def initial(self, h: Any) -> tuple[Any, ...]:
        """The combined state after the first hidden state ``h`` (an external label)."""
        return tuple(c.initial(h) for c in self.constraints)

    def update(self, state: tuple[Any, ...], h: Any) -> tuple[Any, ...]:
        """The combined state after appending the hidden state ``h``."""
        return tuple(c.update(s, h) for c, s in zip(self.constraints, state))

    def feasible(self, state: tuple[Any, ...]) -> bool:
        """Whether a complete sequence with this combined state is feasible."""
        return all(c.feasible(s) for c, s in zip(self.constraints, state))

    def feasible_partial(self, state: tuple[Any, ...], t: int, T: int) -> bool:
        """Whether a prefix of length ``t`` may still be completed to length ``T``."""
        return all(c.feasible_partial(s, t, T) for c, s in zip(self.constraints, state))


@register_representation("recursive", HiddenMarkovModel, families=(None, "recursive"))
def build_recursive_hmm_representation(
    cmodel: ConstrainedModel,
) -> RecursiveHMMRepresentation:
    return RecursiveHMMRepresentation(cmodel)

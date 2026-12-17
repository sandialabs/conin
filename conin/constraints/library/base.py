"""The base class of the library constraints, and their logical combinations."""

from collections.abc import Callable
from typing import Any, ClassVar

from conin.constraints.base import Constraint
from conin.exceptions import InvalidInputError
from conin.util.frozen import freeze

FAMILY_PREFERENCE = ("mvr", "recursive", "oracle", "factor_oracle", "smoek")
"""The families a representation writes a library constraint in, best first.

A representation uses the first of them that the constraint takes and the
representation accepts (e.g. ``"oracle"`` for A*, whose oracles prune
partial sequences, and ``"smoek"`` for the integer program).
"""


class LibraryConstraint:
    """A constraint described independently of a constraint family.

    A library constraint says *what* must hold (e.g. "between 10 and 12 h0
    states"); :meth:`to` writes it in a constraint family, so the same
    description can be solved by every method that accepts one of
    :attr:`families`.

    A library constraint can also be given to a
    :class:`~conin.constrained_models.ConstrainedGraphicalModel` as it is: each
    method then writes it in a family that its representation accepts (see
    :data:`FAMILY_PREFERENCE`).

    Subclasses override :attr:`families` and implement one ``_to_<family>``
    method per family.
    """

    family: ClassVar[str] = "library"
    """str: The pseudo-family of library constraints in a constrained model."""

    @property
    def families(self) -> tuple[str, ...]:
        """tuple of str: The families :meth:`to` can write this constraint in."""
        return ()

    def __init__(self, name: str) -> None:
        self._set(name=name)

    def _set(self, **attributes: Any) -> None:
        """Set attributes, as read-only copies; only for ``__init__``."""
        for key, value in attributes.items():
            object.__setattr__(self, key, freeze(value))

    def __setattr__(self, name: str, value: Any) -> None:
        # Library constraints are immutable, like constraints (see
        # architecture.rst, "Immutability").
        raise AttributeError(f"{type(self).__name__} is immutable; cannot set {name!r}")

    name: str

    def _check_family(self, family: str) -> None:
        if family not in self.families:
            raise InvalidInputError(
                f"The constraint {self.name} cannot be written in the "
                f"{family!r} family; its families are "
                + ", ".join(repr(f) for f in self.families)
            )

    def to(self, family: str) -> Constraint:
        """This constraint written in ``family``.

        Parameters
        ----------
        family : str
            A constraint family, one of :attr:`families`.

        Returns
        -------
        Constraint
            A constraint of that family (e.g. an
            :class:`~conin.constraints.OracleConstraint` for ``"oracle"``).

        Raises
        ------
        InvalidInputError
            If this constraint cannot be written in ``family``.
        """
        self._check_family(family)
        writer: Callable[[], Constraint] = getattr(self, "_to_" + family)
        return writer()

    def negation(self) -> "LibraryConstraint | None":
        """The library constraint that holds exactly when this one doesn't.

        ``None`` if there is none (then :func:`~conin.constraints.Not` of it
        is written with the family's own negation).
        """
        return None

    def __repr__(self) -> str:
        return f"<{type(self).__name__} {self.name}>"

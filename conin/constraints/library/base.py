"""The base class of the library constraints, and their logical combinations."""

from collections.abc import Callable, Iterable
from typing import Any

from conin.constraints.base import Constraint
from conin.constraints.logic import check_parts, combination_name, combine
from conin.constraints.logic_ops import NAMES, reduce
from conin.exceptions import InvalidInputError
from conin.util.frozen import freeze


class LibraryConstraint:
    """A constraint described independently of a constraint family.

    A library constraint says *what* must hold (e.g. "between 10 and 12 h0
    states"); :meth:`to` writes it in a constraint family, so the same
    description can be solved by every method that accepts one of
    :attr:`families`.

    Subclasses override :attr:`families` and implement one ``_to_<family>``
    method per family.
    """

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

        ``None`` if there is none; :func:`negate` then has no smoek form.
        """
        return None

    def __and__(self, other: "LibraryConstraint") -> "LibraryConstraint":
        return Logic("and", [self, other])

    def __or__(self, other: "LibraryConstraint") -> "LibraryConstraint":
        return Logic("or", [self, other])

    def __xor__(self, other: "LibraryConstraint") -> "LibraryConstraint":
        return Logic("xor", [self, other])

    def __invert__(self) -> "LibraryConstraint":
        return Logic("not", [self])

    def __repr__(self) -> str:
        return f"<{type(self).__name__} {self.name}>"


class Logic(LibraryConstraint):
    """The logical ``op`` (``"and"``, ``"or"``, ``"xor"`` or ``"not"``) of ``parts``.

    :meth:`to` writes each part in the family and combines them with
    :func:`conin.constraints.logic.combine`, so a combination takes every
    family that all of its parts take.  ``not`` of a constraint with an exact
    negation (``not state_count(s, at_least=k)`` is ``state_count(s,
    at_most=k - 1)``) is written as that negation, which in the linear
    families needs no auxiliary variable.  The oracle forms of ``not``
    cannot prune partial assignments.
    """

    op: str
    parts: tuple[LibraryConstraint, ...]

    def __init__(self, op: str, parts: Iterable[LibraryConstraint]) -> None:
        parts = list(parts)
        check_parts(op, parts)
        for p in parts:
            if not isinstance(p, LibraryConstraint):
                raise InvalidInputError(
                    f"{NAMES[op]} combines library constraints, got "
                    f"{type(p).__name__}; write the library constraints in "
                    "that family with .to(family) first"
                )
        super().__init__(combination_name(op, parts))
        self._set(op=op, parts=tuple(parts))

    @property
    def families(self) -> tuple[str, ...]:
        return tuple(
            f
            for f in self.parts[0].families
            if all(f in p.families for p in self.parts)
        )

    def negation(self) -> LibraryConstraint | None:
        if self.op == "not":
            return self.parts[0]
        if self.op == "or" or (self.op == "and" and len(self.parts) == 1):
            negs = [p.negation() for p in self.parts]
            found = [n for n in negs if n is not None]
            if len(found) == len(negs):
                return found[0] if len(found) == 1 else Logic("and", found)
        return None

    def holds(self, xs: Any, T: int | None = None) -> bool:
        """Whether the state sequence ``xs`` satisfies this combination.

        For combinations of sequence constraints (or of combinations of them).
        """
        xs = list(xs)
        parts: tuple[Any, ...] = self.parts
        return reduce(self.op, (p.holds(xs) for p in parts))

    def to(self, family: str) -> Constraint:
        self._check_family(family)
        if self.op == "not":
            negation = self.parts[0].negation()
            if negation is not None:
                return negation.to(family)._replace(name=self.name)
        return combine(self.op, [p.to(family) for p in self.parts], self.name)

"""The base class of the library constraints."""

import functools
from collections.abc import Callable
from typing import Any

from conin.constraints.base import Constraint
from conin.exceptions import InvalidInputError


def _combine(op: str, parts: list["LibraryConstraint"]) -> "LibraryConstraint":
    """The logical ``op`` of ``parts``; :mod:`.logic` sets :data:`COMBINE`."""
    return COMBINE[0](op, parts)


COMBINE: list[Callable[[str, list[Any]], Any]] = []
"""The combinator behind ``&``, ``|``, ``^`` and ``~`` (set by ``logic.py``,
which imports this module, so the operators need no import here)."""


class LibraryConstraint:
    """A constraint described independently of a constraint family.

    A library constraint says *what* must hold (e.g. "between 10 and 12 h0
    states"); :meth:`to` writes it in a constraint family, so the same
    description can be solved by every method that accepts one of
    :attr:`families`.

    Subclasses set :attr:`families` and implement one ``_to_<family>`` method
    per family.
    """

    families: tuple[str, ...] = ()
    """tuple of str: The families :meth:`to` can write this constraint in."""

    _frozen = False

    def __init_subclass__(cls, **kwargs: Any) -> None:
        # Freeze each instance when its outermost __init__ returns, so that
        # library constraints are immutable, like constraints (see
        # architecture.rst, "Immutability").
        super().__init_subclass__(**kwargs)
        init = cls.__dict__.get("__init__")
        if init is None:
            return

        @functools.wraps(init)
        def frozen_init(self: Any, *args: Any, **kw: Any) -> None:
            outermost = not self.__dict__.get("_initializing", False)
            object.__setattr__(self, "_initializing", True)
            try:
                init(self, *args, **kw)
            finally:
                if outermost:
                    object.__setattr__(self, "_initializing", False)
            if outermost:
                object.__setattr__(self, "_frozen", True)

        setattr(cls, "__init__", frozen_init)

    def __setattr__(self, name: str, value: Any) -> None:
        if self._frozen:
            raise AttributeError(
                f"{type(self).__name__} is immutable; cannot set {name!r}"
            )
        object.__setattr__(self, name, value)

    def __init__(self, name: str) -> None:
        self.name = name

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
        if family not in self.families:
            raise InvalidInputError(
                f"The constraint {self.name} cannot be written in the "
                f"{family!r} family; its families are "
                + ", ".join(repr(f) for f in self.families)
            )
        writer: Callable[[], Constraint] = getattr(self, "_to_" + family)
        return writer()

    def negation(self) -> "LibraryConstraint | None":
        """The library constraint that holds exactly when this one doesn't.

        ``None`` if there is none; :func:`negate` then has no smoek form.
        """
        return None

    def __and__(self, other: "LibraryConstraint") -> "LibraryConstraint":
        return _combine("and", [self, other])

    def __or__(self, other: "LibraryConstraint") -> "LibraryConstraint":
        return _combine("or", [self, other])

    def __xor__(self, other: "LibraryConstraint") -> "LibraryConstraint":
        return _combine("xor", [self, other])

    def __invert__(self) -> "LibraryConstraint":
        return _combine("not", [self])

    def __repr__(self) -> str:
        return f"<{type(self).__name__} {self.name}>"


def bounds_name(lb: int | None, ub: int | None) -> str:
    """``"exactly=n"``, ``"at_least=lb"``, ``"at_most=ub"`` or both, for names."""
    if lb == ub:
        return f"exactly={lb}"
    parts = [
        f"at_least={lb}" if lb is not None else "",
        f"at_most={ub}" if ub is not None else "",
    ]
    return ", ".join(p for p in parts if p)


def check_bounds(lb: int | None, ub: int | None) -> None:
    """Raise ``InvalidInputError`` unless ``0 <= lb <= ub`` (either may be ``None``)."""
    if lb is None and ub is None:
        raise InvalidInputError("A count needs at_least=, at_most= or exactly=")
    if (lb is not None and lb < 0) or (ub is not None and ub < 0):
        raise InvalidInputError(
            f"Count bounds must not be negative, got at_least={lb}, at_most={ub}"
        )
    if lb is not None and ub is not None and lb > ub:
        raise InvalidInputError(f"at_least={lb} is above at_most={ub}")


def bounds_hold(n: int, lb: int | None, ub: int | None) -> bool:
    """Whether ``lb <= n <= ub`` (a ``None`` bound always holds)."""
    return (lb is None or n >= lb) and (ub is None or n <= ub)

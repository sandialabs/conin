"""Logical combinations (and, or, xor, not, implies) of library constraints.

:class:`~.base.Logic` itself lives with the base class, so that ``&``, ``|``,
``^`` and ``~`` can build it.
"""

from .base import LibraryConstraint, Logic


def all_of(*constraints: LibraryConstraint) -> Logic:
    """All of ``constraints`` hold (also ``a & b``)."""
    return Logic("and", constraints)


def any_of(*constraints: LibraryConstraint) -> Logic:
    """At least one of ``constraints`` holds (also ``a | b``)."""
    return Logic("or", constraints)


def exactly_one_of(*constraints: LibraryConstraint) -> Logic:
    """Exactly one of ``constraints`` holds (also ``a ^ b`` for two)."""
    return Logic("xor", constraints)


def negate(constraint: LibraryConstraint) -> Logic:
    """``constraint`` does not hold (also ``~a``)."""
    return Logic("not", [constraint])


def implies(*, condition: LibraryConstraint, consequence: LibraryConstraint) -> Logic:
    """If ``condition`` holds, so does ``consequence`` (``~condition | consequence``)."""
    return Logic("or", [negate(condition), consequence])

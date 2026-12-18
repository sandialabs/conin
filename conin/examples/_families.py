"""Choose the constraints of an example for a constraint family."""

from collections.abc import Callable
from typing import Any

from conin.constraints.library import LibraryConstraint
from conin.exceptions import InvalidInputError

_LIST = object()


class _Families(Exception):
    """Raised by constraints_for to report the families (see ``families``)."""

    def __init__(self, names: list[str]) -> None:
        self.names = names


def families(builder: Callable[..., Any]) -> list[str]:
    """The constraint families a constrained example builder takes.

    For example, ``families(abc_all_different_mn)`` is ``["library", "pyomo",
    "toulbar2"]``: ``"library"`` is a ready-made constraint of
    :mod:`conin.constraints.library`, which works with every method that can
    solve it, and ``"pyomo"`` and ``"toulbar2"`` are the same constraint
    written by hand for those backends.
    """
    try:
        builder(family=_LIST)
    except _Families as e:
        return e.names
    raise TypeError(f"{builder.__name__} does not take a constraint family")


def constraints_for(
    example: str, family: str, builders: dict[str, Callable[[], Any]]
) -> Any:
    """The constraints that ``builders[family]()`` returns.

    Raises ``InvalidInputError`` naming the families of ``example`` if it has
    no constraints of ``family``.
    """
    builders = dict(sorted(builders.items(), key=lambda kv: ORDER.index(kv[0])))
    if family is _LIST:
        raise _Families(list(builders))
    if family not in builders:
        raise InvalidInputError(
            f"{example} has no {family!r} constraints; its families are "
            + ", ".join(repr(f) for f in builders)
        )
    return builders[family]()


#: The order in which examples list their families.
ORDER = ["library", "pyomo", "toulbar2"]


def library_families(constraint: LibraryConstraint) -> dict[str, Callable[[], Any]]:
    """The ``"library"`` builder of ``constraint``, for ``constraints_for``.

    The constrained model gets the library constraint itself, which every
    method writes in a form it can use.
    """
    return {"library": lambda: [constraint]}

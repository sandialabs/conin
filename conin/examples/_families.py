"""Choose the constraints of an example for a constraint family."""

from collections.abc import Callable
from typing import Any

from conin.exceptions import InvalidInputError

_LIST = object()


class _Families(Exception):
    """Raised by constraints_for to report the families (see ``families``)."""

    def __init__(self, names: list[str]) -> None:
        self.names = names


def families(builder: Callable[..., Any]) -> list[str]:
    """The constraint families a constrained example builder takes.

    For example, ``families(abc_all_different_mn)`` is ``["pyomo", "smoek",
    "toulbar2", "factor_oracle"]``.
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
    if family is _LIST:
        raise _Families(list(builders))
    if family not in builders:
        raise InvalidInputError(
            f"{example} has no {family!r} constraints; its families are "
            + ", ".join(repr(f) for f in builders)
        )
    return builders[family]()

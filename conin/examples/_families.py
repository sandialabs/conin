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
ORDER = ["pyomo", "smoek", "toulbar2", "factor_oracle", "oracle", "recursive", "mvr"]


def library_families(
    constraint: LibraryConstraint, families: list[str] | None = None
) -> dict[str, Callable[[], Any]]:
    """A builder per family of the library ``constraint``, for ``constraints_for``.

    ``families`` restricts them, e.g. to the families a Bayesian network takes
    (a constraint on ``times=`` steps also has the HMM-only families).
    """

    def builder(family: str) -> Callable[[], Any]:
        return lambda: constraint.to(family)

    return {
        f: builder(f) for f in constraint.families if families is None or f in families
    }

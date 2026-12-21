"""Conditions that say when an option applies (``applies=`` on a field).

A condition looks at the other options' values and at a few facts about
the query (:class:`Context`).  It can be printed (``str``), so the docs
table shows the same rule that :func:`conin.options.start`
enforces.
"""

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class Context:
    """Facts about a query that decide whether an option applies.

    ``model`` is ``"mn"``, ``"bn"``, ``"dbn"`` or ``"hmm"``;
    ``constrained`` is whether the model has constraints; ``format`` is the
    file format, for the tasks that read or write files.
    """

    model: str | None = None
    constrained: bool = False
    format: str | None = None


@dataclass(frozen=True)
class Not:
    """Matches any value except ``value``."""

    value: Any

    def matches(self, value: Any) -> bool:
        return value != self.value

    def __str__(self) -> str:
        return f"not {self.value!r}"


@dataclass(frozen=True)
class OneOf:
    """Matches any of ``values``."""

    values: tuple[Any, ...]

    def __init__(self, *values: Any) -> None:
        object.__setattr__(self, "values", values)

    def matches(self, value: Any) -> bool:
        return value in self.values

    def __str__(self) -> str:
        return " or ".join(map(repr, self.values))


def _matches(expected: Any, value: Any) -> bool:
    if isinstance(expected, (Not, OneOf)):
        return expected.matches(value)
    return value == expected


class When:
    """An option applies when every named option or context fact matches.

    ``When(solver="gurobi", use_cut_generation=True)``; a value may be
    :class:`Not` or :class:`OneOf`.  The names ``model`` and
    ``constrained`` (and ``format``) are read from the :class:`Context`, the
    others from the options.
    """

    CONTEXT_NAMES = ("model", "constrained", "format")

    def __init__(self, **conditions: Any) -> None:
        self.conditions = conditions

    def holds(self, options: Any, context: Context) -> bool:
        for name, expected in self.conditions.items():
            if name in self.CONTEXT_NAMES:
                value = getattr(context, name)
            else:
                value = options._peek(name)
            if not _matches(expected, value):
                return False
        return True

    def __str__(self) -> str:
        def one(name: str, expected: Any) -> str:
            if isinstance(expected, Not):
                return f"{name} is {expected}"
            if isinstance(expected, OneOf):
                return f"{name} is {expected}"
            return f"{name}={expected!r}"

        return " and ".join(one(n, e) for n, e in self.conditions.items())

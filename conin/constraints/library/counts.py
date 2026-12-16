"""Library constraints that count states."""

from collections.abc import Iterable
from typing import Any

from conin.constraints.base import Constraint
from conin.constraints.oracle import FactorOracleConstraint
from conin.constraints.smoek import SmoekConstraint
from conin.util.frozen import freeze

from .base import bounds_hold, bounds_name, check_bounds
from .sequence import SequenceConstraint, _on


def balanced_sum(terms: Iterable[Any]) -> Any:
    """``sum(terms)`` as a balanced tree, or ``0`` if there are none.

    smoek translates a chain ``a + b + c + ...`` recursively, which fails at
    about 200 terms; a balanced tree is only ``log2(n)`` deep.
    """
    terms = list(terms)
    if not terms:
        return 0
    while len(terms) > 1:
        terms = [
            terms[i] + terms[i + 1] if i + 1 < len(terms) else terms[i]
            for i in range(0, len(terms), 2)
        ]
    return terms[0]


def smoek_bounds(total: Any, lb: int | None, ub: int | None) -> list[Any]:
    """The smoek constraints ``lb <= total <= ub``."""
    if lb == ub:
        return [total == lb]
    return [
        c
        for c in (
            None if lb is None else total >= lb,
            None if ub is None else total <= ub,
        )
        if c is not None
    ]


class Count(SequenceConstraint):
    """The number of time steps where ``node`` is ``state`` is in ``[lb, ub]``.

    The automaton state is the count so far, capped at ``ub + 1`` (or at
    ``lb`` without an upper bound), so the MVR form is finite.
    """

    def __init__(
        self,
        state: Any,
        lb: int | None,
        ub: int | None,
        *,
        node: Any = "H",
        time_steps: Any = None,
        name: str | None = None,
    ) -> None:
        check_bounds(lb, ub)
        super().__init__(
            name or f"state_count({state!r}, {bounds_name(lb, ub)}{_on(node)})",
            node,
            time_steps,
        )
        self.state, self.lb, self.ub = state, lb, ub
        self.cap: int = ub + 1 if ub is not None else (lb or 0)

    start = 0

    def update(self, n: int, x: Any, t: int) -> int:
        return min(n + int(x == self.state), self.cap)

    def accept(self, n: int, T: int) -> bool:
        return bounds_hold(n, self.lb, self.ub)

    def partial(self, n: int, t: int, T: int) -> bool:
        return (self.ub is None or n <= self.ub) and (
            self.lb is None or n + (T - t) >= self.lb
        )

    def negation(self) -> "Count | None":
        # not (lb <= n <= ub) is n <= lb - 1 or n >= ub + 1: one count only
        # if one of the bounds is missing (or is trivial).
        if self.lb is None or self.lb == 0:
            return None if self.ub is None else self._with(self.ub + 1, None)
        if self.ub is None:
            return self._with(None, self.lb - 1)
        return None

    def _with(self, lb: int | None, ub: int | None) -> "Count":
        return Count(
            self.state,
            lb,
            ub,
            node=self.node,
            time_steps=self.time_steps,
            name=f"negate({self.name})",
        )

    def _to_smoek(self) -> Constraint:
        def func(M: Any, data: Any) -> list[Any]:
            total = balanced_sum(
                M.V(self.node, t, self.state) for t in self.steps(data)
            )
            return smoek_bounds(total, self.lb, self.ub)

        func.__name__ = self.name
        return SmoekConstraint(func=func, name=self.name)


class CountNodes(Count):
    """The number of ``(node, state)`` pairs of ``targets`` that hold is in ``[lb, ub]``.

    For any model: ``targets`` maps node names to states.
    """

    families: tuple[str, ...] = ("factor_oracle", "smoek")

    def __init__(
        self,
        targets: dict[Any, Any],
        lb: int | None,
        ub: int | None,
        *,
        name: str | None = None,
    ) -> None:
        check_bounds(lb, ub)
        self.targets = freeze(dict(targets))
        self.lb, self.ub = lb, ub
        self.name = (
            name
            or f"count_nodes_in_state({len(self.targets)} nodes, {bounds_name(lb, ub)})"
        )

    def _with(self, lb: int | None, ub: int | None) -> "CountNodes":
        return CountNodes(self.targets, lb, ub, name=f"negate({self.name})")

    def _to_factor_oracle(self) -> Constraint:
        targets, lb, ub = self.targets, self.lb, self.ub

        def func(states: dict[Any, Any]) -> bool:
            return bounds_hold(sum(states[v] == s for v, s in targets.items()), lb, ub)

        return FactorOracleConstraint(func=func, nodes=list(targets), name=self.name)

    def _to_smoek(self) -> Constraint:
        def func(M: Any) -> list[Any]:
            total = balanced_sum(M.V(v, s) for v, s in self.targets.items())
            return smoek_bounds(total, self.lb, self.ub)

        func.__name__ = self.name
        return SmoekConstraint(func=func, name=self.name)

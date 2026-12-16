"""Library constraints that count states."""

from collections.abc import Iterable
from typing import Any, NamedTuple

from conin.constraints.base import Constraint
from conin.constraints.oracle import FactorOracleConstraint
from conin.constraints.smoek import SmoekConstraint
from conin.exceptions import InvalidInputError

from .base import LibraryConstraint
from .sequence import SequenceConstraint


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


class Bounds(NamedTuple):
    """The bounds ``lb <= n <= ub`` of a count (``None``: no bound)."""

    lb: int | None
    ub: int | None

    @classmethod
    def of(
        cls,
        caller: str,
        at_least: int | None = None,
        at_most: int | None = None,
        exactly: int | None = None,
    ) -> "Bounds":
        """The bounds given as the options of ``caller``, checked."""
        if exactly is not None:
            if at_least is not None or at_most is not None:
                raise InvalidInputError(
                    f"{caller} takes exactly= or at_least=/at_most=, not both"
                )
            at_least = at_most = exactly
        lb, ub = at_least, at_most
        if lb is None and ub is None:
            raise InvalidInputError("A count needs at_least=, at_most= or exactly=")
        if (lb is not None and lb < 0) or (ub is not None and ub < 0):
            raise InvalidInputError(
                f"Count bounds must not be negative, got at_least={lb}, at_most={ub}"
            )
        if lb is not None and ub is not None and lb > ub:
            raise InvalidInputError(f"at_least={lb} is above at_most={ub}")
        return cls(lb, ub)

    def __str__(self) -> str:
        """``"exactly=n"``, ``"at_least=lb"``, ``"at_most=ub"`` or both, for names."""
        if self.lb == self.ub:
            return f"exactly={self.lb}"
        parts = [
            f"at_least={self.lb}" if self.lb is not None else "",
            f"at_most={self.ub}" if self.ub is not None else "",
        ]
        return ", ".join(p for p in parts if p)

    def hold(self, n: int) -> bool:
        """Whether ``lb <= n <= ub``."""
        return (self.lb is None or n >= self.lb) and (self.ub is None or n <= self.ub)

    def negation(self) -> "Bounds | None":
        """The bounds that hold exactly when these don't, if there are any.

        ``not (lb <= n <= ub)`` is ``n <= lb - 1 or n >= ub + 1``: a single
        range only if one of the bounds is missing (or is trivial).
        """
        if self.lb is None or self.lb == 0:
            return None if self.ub is None else Bounds(self.ub + 1, None)
        if self.ub is None:
            return Bounds(None, self.lb - 1)
        return None

    def smoek(self, total: Any) -> list[Any]:
        """The smoek constraints ``lb <= total <= ub``."""
        if self.lb == self.ub:
            return [total == self.lb]
        return [
            c
            for c in (
                None if self.lb is None else total >= self.lb,
                None if self.ub is None else total <= self.ub,
            )
            if c is not None
        ]


class Count(SequenceConstraint):
    """The number of time steps where ``node`` is ``state`` is within ``bounds``.

    The automaton state is the count so far, capped at ``ub + 1`` (or at
    ``lb`` without an upper bound), so the MVR form is finite.
    """

    state: Any
    bounds: Bounds
    cap: int

    def __init__(
        self,
        state: Any,
        bounds: Bounds,
        name: str,
        *,
        node: Any = "H",
        time_steps: Any = None,
    ) -> None:
        super().__init__(name, node, time_steps)
        lb, ub = bounds
        self._set(
            state=state,
            bounds=bounds,
            cap=ub + 1 if ub is not None else (lb or 0),
        )

    start = 0

    def update(self, n: int, x: Any, t: int) -> int:
        return min(n + int(x == self.state), self.cap)

    def accept(self, n: int, T: int) -> bool:
        return self.bounds.hold(n)

    def partial(self, n: int, t: int, T: int) -> bool:
        lb, ub = self.bounds
        return (ub is None or n <= ub) and (lb is None or n + (T - t) >= lb)

    def negation(self) -> "Count | None":
        bounds = self.bounds.negation()
        if bounds is None:
            return None
        return Count(
            self.state,
            bounds,
            f"negate({self.name})",
            node=self.node,
            time_steps=self.time_steps,
        )

    def _to_smoek(self) -> Constraint:
        def func(M: Any, data: Any) -> list[Any]:
            return self.bounds.smoek(
                balanced_sum(M.V(self.node, t, self.state) for t in self.steps(data))
            )

        func.__name__ = self.name
        return SmoekConstraint(func=func, name=self.name)


class CountNodes(LibraryConstraint):
    """The number of ``(node, state)`` pairs of ``targets`` that hold is within ``bounds``.

    For any model: ``targets`` maps node names to states.
    """

    @property
    def families(self) -> tuple[str, ...]:
        return ("factor_oracle", "smoek")

    targets: dict[Any, Any]
    bounds: Bounds

    def __init__(self, targets: dict[Any, Any], bounds: Bounds, name: str) -> None:
        super().__init__(name)
        self._set(targets=dict(targets), bounds=bounds)

    def negation(self) -> "CountNodes | None":
        bounds = self.bounds.negation()
        if bounds is None:
            return None
        return CountNodes(self.targets, bounds, f"negate({self.name})")

    def _to_factor_oracle(self) -> Constraint:
        def func(states: dict[Any, Any]) -> bool:
            return self.bounds.hold(
                sum(states[v] == s for v, s in self.targets.items())
            )

        return FactorOracleConstraint(
            func=func, nodes=list(self.targets), name=self.name
        )

    def _to_smoek(self) -> Constraint:
        def func(M: Any) -> list[Any]:
            return self.bounds.smoek(
                balanced_sum(M.V(v, s) for v, s in self.targets.items())
            )

        func.__name__ = self.name
        return SmoekConstraint(func=func, name=self.name)

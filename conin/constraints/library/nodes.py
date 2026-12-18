"""Library constraints that compare the states of several nodes."""

from collections.abc import Iterable
from typing import Any

from conin.constraints.base import Constraint
from conin.constraints.oracle import FactorOracleConstraint
from conin.constraints.smoek import SmoekConstraint
from conin.exceptions import InvalidInputError

from .base import LibraryConstraint
from .counts import balanced_sum


class _NodesConstraint(LibraryConstraint):
    """A constraint on the states of ``nodes`` (any model)."""

    @property
    def families(self) -> tuple[str, ...]:
        return ("factor_oracle", "smoek")

    nodes: tuple[Any, ...]
    states: tuple[Any, ...]

    def __init__(self, nodes: Iterable[Any], states: Iterable[Any], name: str) -> None:
        super().__init__(name)
        self._set(nodes=tuple(nodes), states=tuple(states))
        if len(self.nodes) < 2:
            raise InvalidInputError(f"{name} needs at least two nodes")

    def holds(self, values: list[Any]) -> bool:
        raise NotImplementedError

    def _to_factor_oracle(self) -> Constraint:
        def func(states: dict[Any, Any]) -> bool:
            return self.holds([states[v] for v in self.nodes])

        return FactorOracleConstraint(func=func, nodes=self.nodes, name=self.name)

    def _smoek(self, M: Any) -> list[Any]:
        raise NotImplementedError

    def _to_smoek(self) -> Constraint:
        def func(M: Any) -> list[Any]:
            return self._smoek(M)

        func.__name__ = self.name
        return SmoekConstraint(func=func, name=self.name)


class AllDifferent(_NodesConstraint):
    """No two of ``nodes`` have the same state.

    ``states`` are the states the nodes can take (the smoek form has one
    constraint per state: at most one node takes it).
    """

    def __init__(
        self, nodes: Iterable[Any], states: Iterable[Any], *, name: str | None = None
    ) -> None:
        super().__init__(nodes, states, name or "all_different")

    def holds(self, values: list[Any]) -> bool:
        return len(set(values)) == len(values)

    def _smoek(self, M: Any) -> list[Any]:
        return [balanced_sum(M.V(v, s) for v in self.nodes) <= 1 for s in self.states]


class AllEqual(_NodesConstraint):
    """All of ``nodes`` have the same state (``states``: the states they can take)."""

    def __init__(
        self, nodes: Iterable[Any], states: Iterable[Any], *, name: str | None = None
    ) -> None:
        super().__init__(nodes, states, name or "all_equal")

    def holds(self, values: list[Any]) -> bool:
        return len(set(values)) == 1

    def _smoek(self, M: Any) -> list[Any]:
        first = self.nodes[0]
        return [M.V(v, s) == M.V(first, s) for v in self.nodes[1:] for s in self.states]

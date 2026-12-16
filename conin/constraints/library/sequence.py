"""Library constraints on a sequence of states, written as automata."""

from collections.abc import Hashable, Iterable
from typing import Any

from conin.constraints.base import Constraint
from conin.constraints.mvr.base import HomMVR
from conin.constraints.mvr.constraint import MVRConstraint
from conin.constraints.oracle import FactorOracleConstraint, OracleConstraint
from conin.constraints.recursive import RecursiveConstraint

from .base import LibraryConstraint


def _on(node: Any) -> str:
    """``", node=..."`` for a constraint name, or ``""`` for the default node."""
    return "" if node == "H" else f", node={node!r}"


class SequenceConstraint(LibraryConstraint):
    """A constraint on the states of one node over time, as an automaton.

    The automaton reads the states ``x_0, x_1, ...`` of ``node``: its state
    is ``start``, then ``update(state, x_t, t)`` for each step; the sequence
    is feasible iff ``accept(state, T)`` holds at the end (``T`` steps; the
    empty sequence is feasible iff ``accept(start, 0)``).  ``partial(state, t,
    T)`` says whether a prefix of length ``t`` can still be completed.

    From these the oracle, recursive, MVR and factor oracle forms follow.
    Subclasses whose ``update`` ignores ``t`` and whose ``accept`` ignores
    ``T`` (``homogeneous = True``) also have an MVR form.
    """

    families: tuple[str, ...] = (
        "oracle",
        "factor_oracle",
        "recursive",
        "mvr",
        "smoek",
    )
    homogeneous = True

    def __init__(
        self, name: str, node: Any = "H", time_steps: Iterable[int] | None = None
    ) -> None:
        super().__init__(name)
        self.node = node
        self.time_steps = None if time_steps is None else tuple(time_steps)

    def steps(self, data: Any) -> list[int]:
        """The time steps of ``node``: :attr:`time_steps`, or else ``data.T``."""
        return list(data.T) if self.time_steps is None else list(self.time_steps)

    # The automaton
    start: Hashable = None

    def initial(self, x: Any) -> Hashable:
        """The state after the first step, ``update(start, x, 0)``."""
        return self.update(self.start, x, 0)

    def update(self, state: Any, x: Any, t: int) -> Hashable:
        raise NotImplementedError

    def accept(self, state: Any, T: int) -> bool:
        raise NotImplementedError

    def partial(self, state: Any, t: int, T: int) -> bool:
        return True

    def run(self, xs: Iterable[Any]) -> tuple[Any, int]:
        """The automaton's state after ``xs``, and the length of ``xs``."""
        state, t = self.start, 0
        for x in xs:
            state = self.update(state, x, t)
            t += 1
        return state, t

    def holds(self, xs: Iterable[Any], T: int | None = None) -> bool:
        """Whether the sequence ``xs`` satisfies the constraint."""
        state, t = self.run(xs)
        return self.accept(state, t if T is None else T)

    # The families
    def _to_oracle(self) -> Constraint:
        def func(states: dict[Any, Any]) -> bool:
            return self.holds(states[k] for k in sorted(states))

        def partial_func(T: int, states: dict[Any, Any]) -> bool:
            state, t = self.run(states[k] for k in sorted(states))
            if t >= T:
                return self.accept(state, T)
            return self.partial(state, t, T)

        return OracleConstraint(func=func, partial_func=partial_func, name=self.name)

    def _to_factor_oracle(self) -> Constraint:
        node = self.node

        def nodes(data: Any) -> list[Any]:
            return [(node, t) for t in self.steps(data)]

        def func(states: dict[Any, Any], data: Any) -> bool:
            return self.holds(states[node, t] for t in self.steps(data))

        return FactorOracleConstraint(func=func, nodes=nodes, name=self.name)

    def _to_recursive(self) -> Constraint:
        # The recursive state is (prefix length, automaton state).
        return RecursiveConstraint(
            initial=lambda x: (1, self.initial(x)),
            update=lambda s, x: (s[0] + 1, self.update(s[1], x, s[0])),
            feasible=lambda s: self.accept(s[1], s[0]),
            feasible_partial=lambda s, t, T: (
                self.accept(s[1], T) if s[0] >= T else self.partial(s[1], s[0], T)
            ),
            name=self.name,
        )

    def _to_mvr(self) -> Constraint:
        if not self.homogeneous:
            raise NotImplementedError(
                f"The constraint {self.name} depends on the time step, so it "
                "has no MVR form"
            )

        def build(hidden_markov_model: Any) -> HomMVR:
            hidden = list(hidden_markov_model.hidden_states)
            ini = {x: self.initial(x) for x in hidden}
            # The automaton states reachable from ini.
            reached, todo, upd = set(ini.values()), list(set(ini.values())), {}
            while todo:
                m = todo.pop()
                for x in hidden:
                    n = self.update(m, x, 1)
                    upd[m, x] = n
                    if n not in reached:
                        reached.add(n)
                        todo.append(n)
            m_states = sorted(reached, key=repr)
            return HomMVR(
                hidden_states=hidden,
                mediation_states=m_states,
                ini=ini,
                upd=upd,
                evl={m: self.accept(m, 0) for m in m_states},
            )

        build.__name__ = self.name
        return MVRConstraint(func=build, name=self.name)

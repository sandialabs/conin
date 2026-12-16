"""Library constraints on the order and timing of states."""

from typing import Any

from conin.constraints.base import Constraint
from conin.constraints.smoek import SmoekConstraint

from .counts import balanced_sum
from .sequence import SequenceConstraint


def _smoek(name: str, func: Any) -> Constraint:
    func.__name__ = name
    return SmoekConstraint(func=func, name=name)


class _StateAndNode(SequenceConstraint):
    """A sequence constraint on one ``state`` of ``node``."""

    state: Any

    def __init__(
        self, state: Any, name: str, *, node: Any = "H", time_steps: Any = None
    ) -> None:
        super().__init__(name, node, time_steps)
        self._set(state=state)


class StateAt(_StateAndNode):
    """``node`` is ``state`` at time step ``t`` (0 is the first).

    The automaton state is whether that holds so far.  Depends on the time
    step, so it has no MVR form.
    """

    homogeneous = False

    t: int

    def __init__(self, state: Any, t: int, name: str, **kw: Any) -> None:
        super().__init__(state, name, **kw)
        self._set(t=t)

    start = True

    def update(self, ok: bool, x: Any, t: int) -> bool:
        return ok and (t != self.t or x == self.state)

    def accept(self, ok: bool, T: int) -> bool:
        return ok and self.t < T

    def partial(self, ok: bool, t: int, T: int) -> bool:
        return ok and self.t < T

    def _to_smoek(self) -> Constraint:
        def func(M: Any, data: Any) -> Any:
            return M.V(self.node, self.steps(data)[self.t], self.state) == 1

        return _smoek(self.name, func)


class FinalStateIs(_StateAndNode):
    """``node`` is ``state`` at the last time step.

    The automaton state is whether the last state seen is ``state``.
    """

    start = False

    def update(self, last: bool, x: Any, t: int) -> bool:
        return bool(x == self.state)

    def accept(self, last: bool, T: int) -> bool:
        return last

    def _to_smoek(self) -> Constraint:
        def func(M: Any, data: Any) -> Any:
            return M.V(self.node, self.steps(data)[-1], self.state) == 1

        return _smoek(self.name, func)


class ForbidTransition(SequenceConstraint):
    """``node`` never goes from ``source`` at one step to ``target`` at the next.

    The automaton state is ``(ok, last state was source)``.
    """

    source: Any
    target: Any

    def __init__(self, source: Any, target: Any, name: str, **kw: Any) -> None:
        super().__init__(name, **kw)
        self._set(source=source, target=target)

    start = (True, False)

    def update(self, s: Any, x: Any, t: int) -> Any:
        return (s[0] and not (s[1] and x == self.target), x == self.source)

    def accept(self, s: Any, T: int) -> bool:
        return s[0]

    def partial(self, s: Any, t: int, T: int) -> bool:
        return s[0]

    def _to_smoek(self) -> Constraint:
        def func(M: Any, data: Any) -> list[Any]:
            T = self.steps(data)
            return [
                M.V(self.node, a, self.source) + M.V(self.node, b, self.target) <= 1
                for a, b in zip(T, T[1:])
            ]

        return _smoek(self.name, func)


class _Window(_StateAndNode):
    """A constraint on ``state`` at the steps ``lower, ..., upper - 1``.

    ``upper=None`` is the end of the sequence.  Time steps count from the
    first one (0).  Depends on the time step, so it has no MVR form.
    """

    homogeneous = False

    lower: int
    upper: int | None

    def __init__(
        self, state: Any, lower: int, upper: int | None, name: str, **kw: Any
    ) -> None:
        super().__init__(state, name, **kw)
        self._set(lower=lower, upper=upper)

    def inside(self, t: int) -> bool:
        """Whether the time step ``t`` is in the window."""
        return t >= self.lower and (self.upper is None or t < self.upper)


class OccursInWindow(_Window):
    """``node`` is ``state`` at least once in the window.

    The automaton state is whether it has been so far.
    """

    start = False

    def update(self, seen: bool, x: Any, t: int) -> bool:
        return seen or (self.inside(t) and x == self.state)

    def accept(self, seen: bool, T: int) -> bool:
        return seen

    def partial(self, seen: bool, t: int, T: int) -> bool:
        end = T if self.upper is None else min(self.upper, T)
        return seen or t < end

    def _to_smoek(self) -> Constraint:
        def func(M: Any, data: Any) -> Any:
            T = self.steps(data)
            inside = [t for i, t in enumerate(T) if self.inside(i)]
            return balanced_sum(M.V(self.node, t, self.state) for t in inside) >= 1

        return _smoek(self.name, func)


class OccursOnlyInWindow(_Window):
    """``node`` is never ``state`` outside the window.

    The automaton state is whether that holds so far.
    """

    start = True

    def update(self, ok: bool, x: Any, t: int) -> bool:
        return ok and (self.inside(t) or x != self.state)

    def accept(self, ok: bool, T: int) -> bool:
        return ok

    def partial(self, ok: bool, t: int, T: int) -> bool:
        return ok

    def _to_smoek(self) -> Constraint:
        def func(M: Any, data: Any) -> list[Any]:
            T = self.steps(data)
            return [
                M.V(self.node, t, self.state) == 0
                for i, t in enumerate(T)
                if not self.inside(i)
            ]

        return _smoek(self.name, func)


class _Ordering(_StateAndNode):
    """The order of ``state`` and the first ``trigger`` of ``node``."""

    trigger: Any

    def __init__(self, state: Any, trigger: Any, name: str, **kw: Any) -> None:
        super().__init__(state, name, **kw)
        self._set(trigger=trigger)


class NeverOccursAfter(_Ordering):
    """``node`` is never ``state`` after the first ``trigger``.

    The automaton state is ``(ok, seen trigger)``.
    """

    start = (True, False)

    def update(self, s: Any, x: Any, t: int) -> Any:
        ok, seen = s
        return (ok and not (seen and x == self.state), seen or x == self.trigger)

    def accept(self, s: Any, T: int) -> bool:
        return s[0]

    def partial(self, s: Any, t: int, T: int) -> bool:
        return s[0]

    def _to_smoek(self) -> Constraint:
        def func(M: Any, data: Any) -> list[Any]:
            # trigger at i and state at j > i is forbidden.
            T, node = self.steps(data), self.node
            return [
                M.V(node, T[i], self.trigger) + M.V(node, T[j], self.state) <= 1
                for i in range(len(T))
                for j in range(i + 1, len(T))
            ]

        return _smoek(self.name, func)


class OccursBefore(_Ordering):
    """If ``node`` is ever ``trigger``, it is ``state`` before the first time.

    The automaton state is the verdict: ``None`` until ``state`` (``True``)
    or ``trigger`` (``False``) occurs.
    """

    start = None

    def update(self, verdict: Any, x: Any, t: int) -> Any:
        if verdict is not None:
            return verdict
        if x == self.trigger:
            return False
        return True if x == self.state else None

    def accept(self, verdict: Any, T: int) -> bool:
        return verdict is not False

    def partial(self, verdict: Any, t: int, T: int) -> bool:
        return verdict is not False

    def _to_smoek(self) -> Constraint:
        def func(M: Any, data: Any) -> list[Any]:
            # A trigger at j that is the first one needs a state before it.
            T, node = self.steps(data), self.node
            return [
                M.V(node, T[j], self.trigger)
                <= balanced_sum(
                    M.V(node, T[i], self.state) + M.V(node, T[i], self.trigger)
                    for i in range(j)
                )
                for j in range(1, len(T))
            ] + [M.V(node, T[0], self.trigger) == 0]

        return _smoek(self.name, func)


class OccursAfter(_Ordering):
    """If ``node`` is ever ``trigger``, it is ``state`` after the first time.

    The automaton state is 0 before the first ``trigger``, 1 while waiting
    for ``state`` after it, and 2 once it has occurred.
    """

    start = 0

    def update(self, s: int, x: Any, t: int) -> int:
        if s == 0:
            return 1 if x == self.trigger else 0
        if s == 1 and x == self.state:
            return 2
        return s

    def accept(self, s: int, T: int) -> bool:
        return s != 1

    def _to_smoek(self) -> Constraint:
        def func(M: Any, data: Any) -> list[Any]:
            # A trigger at i means a state after it, or a trigger earlier
            # (so i is not the first trigger).
            T, node = self.steps(data), self.node
            return [
                M.V(node, T[i], self.trigger)
                <= balanced_sum(
                    [M.V(node, T[j], self.state) for j in range(i + 1, len(T))]
                    + [M.V(node, T[j], self.trigger) for j in range(i)]
                )
                for i in range(len(T))
            ]

        return _smoek(self.name, func)


class Distinct(SequenceConstraint):
    """``node`` has a different state at every time step.

    The automaton state is the set of states seen so far (or ``None`` once
    one repeats), so the MVR form has up to ``2**K`` mediation states.
    The smoek form needs ``states``, the states ``node`` can take.
    """

    states: tuple[Any, ...] | None

    def __init__(self, states: Any, name: str, **kw: Any) -> None:
        super().__init__(name, **kw)
        self._set(states=None if states is None else tuple(states))

    @property
    def has_smoek_form(self) -> bool:
        return self.states is not None

    start: Any = frozenset()

    def update(self, s: Any, x: Any, t: int) -> Any:
        return None if s is None or x in s else s | {x}

    def accept(self, s: Any, T: int) -> bool:
        return s is not None

    def partial(self, s: Any, t: int, T: int) -> bool:
        return s is not None

    def _to_smoek(self) -> Constraint:
        states: tuple[Any, ...] = self.states or ()

        def func(M: Any, data: Any) -> list[Any]:
            T = self.steps(data)
            return [balanced_sum(M.V(self.node, t, s) for t in T) <= 1 for s in states]

        return _smoek(self.name, func)


class Contiguous(SequenceConstraint):
    """Each state of ``node`` occurs in one contiguous block of time steps.

    For example ``1 1 2 2 7 7`` is feasible and ``1 1 2 2 7 7 2`` is not.
    The automaton state is ``(states left behind, current state)``, so the
    MVR form has up to ``K * 2**K`` mediation states.  There is no smoek
    form.
    """

    start: Any = (frozenset(), None)

    def update(self, s: Any, x: Any, t: int) -> Any:
        if s is None or x == s[1]:
            return s
        if t == 0:
            return (frozenset(), x)
        if x in s[0]:
            return None
        return (s[0] | {s[1]}, x)

    def accept(self, s: Any, T: int) -> bool:
        return s is not None

    def partial(self, s: Any, t: int, T: int) -> bool:
        return s is not None

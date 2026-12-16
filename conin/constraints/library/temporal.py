"""Library constraints on the order and timing of states."""

from typing import Any

from conin.constraints.base import Constraint
from conin.constraints.smoek import SmoekConstraint
from conin.exceptions import InvalidInputError

from .counts import balanced_sum
from .sequence import SequenceConstraint, _on

_WINDOW = {"only": "occurs_only_in_window", "at_least_once": "occurs_in_window"}


def _smoek(name: str, func: Any) -> Constraint:
    func.__name__ = name
    return SmoekConstraint(func=func, name=name)


class StateAt(SequenceConstraint):
    """``node`` is ``state`` at time step ``t``; ``t = -1`` is the last one.

    The automaton state is ``(ok, last)``: whether step ``t`` (for ``t >= 0``)
    had ``state``, and the last state seen (for ``t = -1``).  Only ``t = -1``
    has an MVR form, since other steps depend on the time.
    """

    def __init__(
        self,
        state: Any,
        t: int,
        *,
        node: Any = "H",
        time_steps: Any = None,
        name: str | None = None,
    ) -> None:
        if t < -1:
            raise InvalidInputError(
                f"time_step must be 0 or more, or -1 (the last), got {t}"
            )
        super().__init__(
            name or f"state_at_time({state!r}, time_step={t}{_on(node)})",
            node,
            time_steps,
        )
        self.state, self.t = state, t
        self.homogeneous = t == -1
        if t != -1:
            self.families: tuple[str, ...] = (
                "oracle",
                "factor_oracle",
                "recursive",
                "smoek",
            )

    start = (True, False)

    def update(self, s: Any, x: Any, t: int) -> Any:
        return (s[0] and (t != self.t or x == self.state), x == self.state)

    def accept(self, s: Any, T: int) -> bool:
        if self.t == -1:
            return s[1]
        return self.t < T and s[0]

    def partial(self, s: Any, t: int, T: int) -> bool:
        return s[0] and self.t < T

    def _to_smoek(self) -> Constraint:
        def func(M: Any, data: Any) -> Any:
            return M.V(self.node, self.steps(data)[self.t], self.state) == 1

        return _smoek(self.name, func)


class ForbidTransition(SequenceConstraint):
    """``node`` never goes from ``source`` at one step to ``target`` at the next."""

    def __init__(
        self,
        source: Any,
        target: Any,
        *,
        node: Any = "H",
        time_steps: Any = None,
        name: str | None = None,
    ) -> None:
        super().__init__(
            name
            or f"forbid_transition(from_state={source!r}, to_state={target!r}{_on(node)})",
            node,
            time_steps,
        )
        self.source, self.target = source, target

    # The automaton state is (ok, last state was source).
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


class InWindow(SequenceConstraint):
    """``state`` occurs only in, or at least once in, the steps ``lower..upper-1``.

    ``mode="only"``: ``node`` is never ``state`` outside the window;
    ``mode="at_least_once"``: it is ``state`` at least once inside it.
    ``upper=None`` is the end of the sequence.  Time steps count from the
    first one (0).  Depends on the time step, so it has no MVR form.
    """

    families: tuple[str, ...] = ("oracle", "factor_oracle", "recursive", "smoek")
    homogeneous = False

    def __init__(
        self,
        state: Any,
        lower: int = 0,
        upper: int | None = None,
        *,
        mode: str = "only",
        node: Any = "H",
        time_steps: Any = None,
        name: str | None = None,
    ) -> None:
        if mode not in ("only", "at_least_once"):
            raise InvalidInputError(
                f"mode must be 'only' or 'at_least_once', got {mode!r}"
            )
        super().__init__(
            name
            or f"{_WINDOW[mode]}({state!r}, start={lower}, end={upper}{_on(node)})",
            node,
            time_steps,
        )
        self.state, self.lower, self.upper, self.mode = state, lower, upper, mode

    def _inside(self, t: int) -> bool:
        return t >= self.lower and (self.upper is None or t < self.upper)

    # The automaton state is (ok outside so far, seen inside so far).
    start = (True, False)

    def update(self, s: Any, x: Any, t: int) -> Any:
        hit = x == self.state
        if self._inside(t):
            return (s[0], s[1] or hit)
        return (s[0] and not hit, s[1])

    def accept(self, s: Any, T: int) -> bool:
        return s[0] if self.mode == "only" else s[1]

    def partial(self, s: Any, t: int, T: int) -> bool:
        if self.mode == "only":
            return s[0]
        end = T if self.upper is None else min(self.upper, T)
        return s[1] or t < end

    def _to_smoek(self) -> Constraint:
        def func(M: Any, data: Any) -> list[Any]:
            T = self.steps(data)
            inside = [t for i, t in enumerate(T) if self._inside(i)]
            if self.mode == "only":
                return [
                    M.V(self.node, t, self.state) == 0
                    for i, t in enumerate(T)
                    if not self._inside(i)
                ]
            return [balanced_sum(M.V(self.node, t, self.state) for t in inside) >= 1]

        return _smoek(self.name, func)


class Precedence(SequenceConstraint):
    """Order of the states ``first`` and ``second`` of ``node``.

    ``kind``:

    - ``"always_before"``: no ``first`` after the first ``second``;
    - ``"once_before"``: if ``second`` occurs, ``first`` occurs before it;
    - ``"once_after"``: if ``second`` occurs, ``first`` occurs after its
      first occurrence.

    ("``first`` always after ``second``" is ``always_before`` with the two
    swapped.)
    """

    KINDS = ("always_before", "once_before", "once_after")

    def __init__(
        self,
        first: Any,
        second: Any,
        *,
        kind: str = "always_before",
        node: Any = "H",
        time_steps: Any = None,
        name: str | None = None,
    ) -> None:
        if kind not in self.KINDS:
            raise InvalidInputError(f"kind must be one of {self.KINDS}, got {kind!r}")
        super().__init__(
            name or f"{kind}({first!r}, {second!r}{_on(node)})", node, time_steps
        )
        self.first, self.second, self.kind = first, second, kind

    # The automaton state is (ok, seen first, seen second); "ok" is the
    # verdict so far, final once it is False (always/once_before) or settled.
    start = (True, False, False)

    def update(self, s: Any, x: Any, t: int) -> Any:
        ok, seen1, seen2 = s
        if self.kind == "always_before":
            ok = ok and not (seen2 and x == self.first)
        elif self.kind == "once_before":
            ok = ok and not (x == self.second and not seen2 and not seen1)
        else:  # once_after: pending until a first after the first second
            if seen2 and x == self.first:
                seen1 = True
        if self.kind != "once_after":
            seen1 = seen1 or x == self.first
        return (ok, seen1, seen2 or x == self.second)

    def accept(self, s: Any, T: int) -> bool:
        ok, seen1, seen2 = s
        if self.kind == "once_after":
            return not seen2 or seen1
        return ok

    def partial(self, s: Any, t: int, T: int) -> bool:
        return s[0] if self.kind != "once_after" else True

    def _to_smoek(self) -> Constraint:
        a, b, node = self.first, self.second, self.node

        def func(M: Any, data: Any) -> list[Any]:
            T = self.steps(data)
            if self.kind == "always_before":
                # second at i and first at j > i is forbidden.
                return [
                    M.V(node, T[i], b) + M.V(node, T[j], a) <= 1
                    for i in range(len(T))
                    for j in range(i + 1, len(T))
                ]
            if self.kind == "once_before":
                # A second at j that is the first second needs a first before.
                return [
                    M.V(node, T[j], b)
                    <= balanced_sum(
                        M.V(node, T[i], a) + M.V(node, T[i], b) for i in range(j)
                    )
                    for j in range(1, len(T))
                ] + [M.V(node, T[0], b) == 0]
            # once_after: a second at i means a first after it, or a second
            # earlier (so i is not the first second).
            return [
                M.V(node, T[i], b)
                <= balanced_sum(
                    [M.V(node, T[j], a) for j in range(i + 1, len(T))]
                    + [M.V(node, T[j], b) for j in range(i)]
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

    def __init__(
        self,
        states: Any = None,
        *,
        node: Any = "H",
        time_steps: Any = None,
        name: str | None = None,
    ) -> None:
        super().__init__(
            name or f"no_repeated_states({_on(node)[2:]})", node, time_steps
        )
        self.states = None if states is None else tuple(states)
        if self.states is None:
            self.families: tuple[str, ...] = (
                "oracle",
                "factor_oracle",
                "recursive",
                "mvr",
            )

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

    families: tuple[str, ...] = ("oracle", "factor_oracle", "recursive", "mvr")

    def __init__(
        self, *, node: Any = "H", time_steps: Any = None, name: str | None = None
    ) -> None:
        super().__init__(
            name or f"states_in_contiguous_blocks({_on(node)[2:]})", node, time_steps
        )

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

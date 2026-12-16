"""The functions that build the library constraints (re-exported by the package)."""

from typing import Any

from conin.exceptions import InvalidInputError

from .counts import Bounds, Count, CountNodes
from .nodes import AllDifferent, AllEqual
from .temporal import (
    Contiguous,
    Distinct,
    FinalStateIs,
    ForbidTransition,
    NeverOccursAfter,
    OccursAfter,
    OccursBefore,
    OccursInWindow,
    OccursOnlyInWindow,
    StateAt,
)


def _named(kw: dict[str, Any], call: str) -> dict[str, Any]:
    """``kw``, with the name ``call`` (plus any ``node=``) unless it has one.

    The default names repeat the call, e.g. ``"state_count('h0', exactly=2)"``.
    """
    if "name" in kw:
        return kw
    node = kw.get("node", "H")
    if node != "H":
        sep = "" if call.endswith("()") else ", "
        call = f"{call[:-1]}{sep}node={node!r})"
    return {**kw, "name": call}


def state_count(
    state: Any,
    *,
    at_least: int | None = None,
    at_most: int | None = None,
    exactly: int | None = None,
    **kw: Any,
) -> Count:
    """The number of time steps where the node is ``state`` is bounded.

    Give ``at_least``, ``at_most`` or both, or ``exactly``.  For example,
    ``state_count("h0", at_least=10, at_most=12)``.

    ``node=``, ``time_steps=`` and ``name=`` are as for every sequence
    constraint (see the module docstring).
    """
    bounds = Bounds.of("state_count", at_least, at_most, exactly)
    return Count(state, bounds, **_named(kw, f"state_count({state!r}, {bounds})"))


def state_occurs(state: Any, **kw: Any) -> Count:
    """The node is ``state`` at one time step or more.

    ``node=``, ``time_steps=`` and ``name=`` are as for every sequence
    constraint (see the module docstring).
    """
    return Count(state, Bounds(1, None), **_named(kw, f"state_occurs({state!r})"))


def state_never_occurs(state: Any, **kw: Any) -> Count:
    """The node is ``state`` at no time step.

    ``node=``, ``time_steps=`` and ``name=`` are as for every sequence
    constraint (see the module docstring).
    """
    return Count(state, Bounds(None, 0), **_named(kw, f"state_never_occurs({state!r})"))


def state_at_time(state: Any, *, time_step: int, **kw: Any) -> StateAt | FinalStateIs:
    """The node is ``state`` at ``time_step`` (0 is the first; -1 the last).

    ``node=``, ``time_steps=`` and ``name=`` are as for every sequence
    constraint (see the module docstring).
    """
    if time_step < -1:
        raise InvalidInputError(
            f"time_step must be 0 or more, or -1 (the last), got {time_step}"
        )
    kw = _named(kw, f"state_at_time({state!r}, time_step={time_step})")
    if time_step == -1:
        return FinalStateIs(state, **kw)
    return StateAt(state, time_step, **kw)


def final_state_is(state: Any, **kw: Any) -> FinalStateIs:
    """The node is ``state`` at the last time step.

    ``node=``, ``time_steps=`` and ``name=`` are as for every sequence
    constraint (see the module docstring).
    """
    return FinalStateIs(state, **_named(kw, f"final_state_is({state!r})"))


def forbid_transition(*, from_state: Any, to_state: Any, **kw: Any) -> ForbidTransition:
    """The node is never ``from_state`` at one time step and ``to_state`` at the next.

    ``node=``, ``time_steps=`` and ``name=`` are as for every sequence
    constraint (see the module docstring).
    """
    call = f"forbid_transition(from_state={from_state!r}, to_state={to_state!r})"
    return ForbidTransition(from_state, to_state, **_named(kw, call))


def occurs_in_window(
    state: Any, *, start: int = 0, end: int | None = None, **kw: Any
) -> OccursInWindow:
    """The node is ``state`` at least once at the time steps ``start, ..., end - 1``.

    ``end`` is exclusive, as in ``range(start, end)``; ``None`` is the end of
    the sequence.

    ``node=``, ``time_steps=`` and ``name=`` are as for every sequence
    constraint (see the module docstring).
    """
    call = f"occurs_in_window({state!r}, start={start}, end={end})"
    return OccursInWindow(state, start, end, **_named(kw, call))


def occurs_only_in_window(
    state: Any, *, start: int = 0, end: int | None = None, **kw: Any
) -> OccursOnlyInWindow:
    """The node is ``state`` only at the time steps ``start, ..., end - 1``.

    ``end`` is exclusive, as in ``range(start, end)``; ``None`` is the end of
    the sequence.

    ``node=``, ``time_steps=`` and ``name=`` are as for every sequence
    constraint (see the module docstring).
    """
    call = f"occurs_only_in_window({state!r}, start={start}, end={end})"
    return OccursOnlyInWindow(state, start, end, **_named(kw, call))


def never_occurs_after(state: Any, *, after_first: Any, **kw: Any) -> NeverOccursAfter:
    """The node is never ``state`` after the first time it is ``after_first``.

    For example, ``never_occurs_after("training", after_first="deployed")``.

    ``node=``, ``time_steps=`` and ``name=`` are as for every sequence
    constraint (see the module docstring).
    """
    call = f"never_occurs_after({state!r}, after_first={after_first!r})"
    return NeverOccursAfter(state, after_first, **_named(kw, call))


def occurs_before(state: Any, *, before_first: Any, **kw: Any) -> OccursBefore:
    """If the node is ever ``before_first``, it is ``state`` before the first time.

    For example, ``occurs_before("login", before_first="purchase")``.

    ``node=``, ``time_steps=`` and ``name=`` are as for every sequence
    constraint (see the module docstring).
    """
    call = f"occurs_before({state!r}, before_first={before_first!r})"
    return OccursBefore(state, before_first, **_named(kw, call))


def occurs_after(state: Any, *, after_first: Any, **kw: Any) -> OccursAfter:
    """If the node is ever ``after_first``, it is ``state`` after the first time.

    For example, ``occurs_after("recovery", after_first="failure")``.

    ``node=``, ``time_steps=`` and ``name=`` are as for every sequence
    constraint (see the module docstring).
    """
    call = f"occurs_after({state!r}, after_first={after_first!r})"
    return OccursAfter(state, after_first, **_named(kw, call))


def no_repeated_states(*, states: Any = None, **kw: Any) -> Distinct:
    """The node has a different state at every time step.

    ``states`` (the states the node can take) is needed only for the smoek
    form.

    ``node=``, ``time_steps=`` and ``name=`` are as for every sequence
    constraint (see the module docstring).
    """
    return Distinct(states, **_named(kw, "no_repeated_states()"))


def states_in_contiguous_blocks(**kw: Any) -> Contiguous:
    """Each state of the node occurs in one block of consecutive time steps.

    For example ``a a b b c`` is feasible and ``a b a`` is not.

    ``node=``, ``time_steps=`` and ``name=`` are as for every sequence
    constraint (see the module docstring).
    """
    return Contiguous(**_named(kw, "states_in_contiguous_blocks()"))


def count_nodes_in_state(
    targets: dict[Any, Any],
    *,
    at_least: int | None = None,
    at_most: int | None = None,
    exactly: int | None = None,
    **kw: Any,
) -> CountNodes:
    """The number of nodes ``v`` of ``targets`` with state ``targets[v]`` is bounded.

    For any model.  For example, ``count_nodes_in_state({("A", 8): 1, ("A",
    9): 1}, at_most=1)``: the two nodes are not both 1.
    """
    bounds = Bounds.of("count_nodes_in_state", at_least, at_most, exactly)
    name = kw.pop("name", f"count_nodes_in_state({len(targets)} nodes, {bounds})")
    return CountNodes(targets, bounds, name=name, **kw)


def all_different(*, nodes: Any, states: Any, **kw: Any) -> AllDifferent:
    """No two of ``nodes`` have the same state (``states``: the states they can take)."""
    return AllDifferent(nodes, states, **kw)


def all_equal(*, nodes: Any, states: Any, **kw: Any) -> AllEqual:
    """All of ``nodes`` have the same state (``states``: the states they can take)."""
    return AllEqual(nodes, states, **kw)

"""Ready-made constraints, written once for every constraint family.

Each function returns a :class:`LibraryConstraint`, a description of the
constraint that is not tied to a family; :meth:`LibraryConstraint.to` writes
it in one::

    state_count("h0", at_least=10, at_most=12).to("smoek")

Every option is a keyword argument, so a call says what it constrains.

The constraints on a sequence (the state counts, ``state_at_time``,
``forbid_transition``, the windows and the orderings) constrain the states of
one node over time: ``("H", t)`` by default, the hidden states of an HMM;
``node=`` names another node of a DBN, and ``time_steps=`` gives the time
steps explicitly (for a Bayesian or Markov network whose nodes are
``(node, i)``).  Time steps count from the first one, 0.  A window
``start=s, end=e`` is the time steps ``s, s + 1, ..., e - 1``: ``end`` is
*exclusive*, as in ``range(s, e)``, and ``end=None`` is the end of the
sequence.  They take the
``"oracle"``, ``"factor_oracle"``, ``"recursive"``, ``"smoek"`` and (when they
don't depend on the time step) ``"mvr"`` families.  The constraints on
several nodes (``count_nodes_in_state``, ``all_different``, ``all_equal``) take
``"factor_oracle"`` and ``"smoek"``; smoek constraints also work with the
pyomo and toulbar2 methods.

``all_of``, ``any_of``, ``exactly_one_of``, ``negate`` and ``implies`` (or ``&``,
``|``, ``^`` and ``~``) combine library constraints into another one; see
:class:`Logic` for the families a combination takes.
"""

from typing import Any

from conin.exceptions import InvalidInputError

from .base import LibraryConstraint
from .counts import Count, CountNodes
from .logic import Logic, all_of, any_of, exactly_one_of, implies, negate
from .nodes import AllDifferent, AllEqual
from .sequence import SequenceConstraint, _on
from .temporal import (
    Contiguous,
    Distinct,
    ForbidTransition,
    InWindow,
    Precedence,
    StateAt,
)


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
    if exactly is not None:
        if at_least is not None or at_most is not None:
            raise InvalidInputError(
                "state_count takes exactly= or at_least=/at_most=, not both"
            )
        at_least = at_most = exactly
    return Count(state, at_least, at_most, **kw)


def state_occurs(state: Any, **kw: Any) -> Count:
    """The node is ``state`` at one time step or more.

    ``node=``, ``time_steps=`` and ``name=`` are as for every sequence
    constraint (see the module docstring).
    """
    return Count(
        state,
        1,
        None,
        name=kw.pop("name", f"state_occurs({state!r}{_on(kw.get('node', 'H'))})"),
        **kw,
    )


def state_never_occurs(state: Any, **kw: Any) -> Count:
    """The node is ``state`` at no time step.

    ``node=``, ``time_steps=`` and ``name=`` are as for every sequence
    constraint (see the module docstring).
    """
    return Count(
        state,
        None,
        0,
        name=kw.pop("name", f"state_never_occurs({state!r}{_on(kw.get('node', 'H'))})"),
        **kw,
    )


def state_at_time(state: Any, *, time_step: int, **kw: Any) -> StateAt:
    """The node is ``state`` at ``time_step`` (0 is the first; -1 the last).

    ``node=``, ``time_steps=`` and ``name=`` are as for every sequence
    constraint (see the module docstring).
    """
    return StateAt(state, time_step, **kw)


def final_state_is(state: Any, **kw: Any) -> StateAt:
    """The node is ``state`` at the last time step.

    ``node=``, ``time_steps=`` and ``name=`` are as for every sequence
    constraint (see the module docstring).
    """
    return StateAt(
        state,
        -1,
        name=kw.pop("name", f"final_state_is({state!r}{_on(kw.get('node', 'H'))})"),
        **kw,
    )


def forbid_transition(*, from_state: Any, to_state: Any, **kw: Any) -> ForbidTransition:
    """The node is never ``from_state`` at one time step and ``to_state`` at the next.

    ``node=``, ``time_steps=`` and ``name=`` are as for every sequence
    constraint (see the module docstring).
    """
    return ForbidTransition(from_state, to_state, **kw)


def occurs_in_window(
    state: Any, *, start: int = 0, end: int | None = None, **kw: Any
) -> InWindow:
    """The node is ``state`` at least once at the time steps ``start, ..., end - 1``.

    ``end`` is exclusive, as in ``range(start, end)``; ``None`` is the end of
    the sequence.

    ``node=``, ``time_steps=`` and ``name=`` are as for every sequence
    constraint (see the module docstring).
    """
    return InWindow(state, start, end, mode="at_least_once", **kw)


def occurs_only_in_window(
    state: Any, *, start: int = 0, end: int | None = None, **kw: Any
) -> InWindow:
    """The node is ``state`` only at the time steps ``start, ..., end - 1``.

    ``end`` is exclusive, as in ``range(start, end)``; ``None`` is the end of
    the sequence.

    ``node=``, ``time_steps=`` and ``name=`` are as for every sequence
    constraint (see the module docstring).
    """
    return InWindow(state, start, end, mode="only", **kw)


def never_occurs_after(state: Any, *, after_first: Any, **kw: Any) -> Precedence:
    """The node is never ``state`` after the first time it is ``after_first``.

    For example, ``never_occurs_after("training", after_first="deployed")``.

    ``node=``, ``time_steps=`` and ``name=`` are as for every sequence
    constraint (see the module docstring).
    """
    name = kw.pop("name", f"never_occurs_after({state!r}, after_first={after_first!r})")
    return Precedence(state, after_first, kind="always_before", name=name, **kw)


def occurs_before(state: Any, *, before_first: Any, **kw: Any) -> Precedence:
    """If the node is ever ``before_first``, it is ``state`` before the first time.

    For example, ``occurs_before("login", before_first="purchase")``.

    ``node=``, ``time_steps=`` and ``name=`` are as for every sequence
    constraint (see the module docstring).
    """
    name = kw.pop("name", f"occurs_before({state!r}, before_first={before_first!r})")
    return Precedence(state, before_first, kind="once_before", name=name, **kw)


def occurs_after(state: Any, *, after_first: Any, **kw: Any) -> Precedence:
    """If the node is ever ``after_first``, it is ``state`` after the first time.

    For example, ``occurs_after("recovery", after_first="failure")``.

    ``node=``, ``time_steps=`` and ``name=`` are as for every sequence
    constraint (see the module docstring).
    """
    name = kw.pop("name", f"occurs_after({state!r}, after_first={after_first!r})")
    return Precedence(state, after_first, kind="once_after", name=name, **kw)


def no_repeated_states(*, states: Any = None, **kw: Any) -> Distinct:
    """The node has a different state at every time step.

    ``states`` (the states the node can take) is needed only for the smoek
    form.

    ``node=``, ``time_steps=`` and ``name=`` are as for every sequence
    constraint (see the module docstring).
    """
    return Distinct(states, **kw)


def states_in_contiguous_blocks(**kw: Any) -> Contiguous:
    """Each state of the node occurs in one block of consecutive time steps.

    For example ``a a b b c`` is feasible and ``a b a`` is not.

    ``node=``, ``time_steps=`` and ``name=`` are as for every sequence
    constraint (see the module docstring).
    """
    return Contiguous(**kw)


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
    if exactly is not None:
        if at_least is not None or at_most is not None:
            raise InvalidInputError(
                "count_nodes_in_state takes exactly= or at_least=/at_most=, not both"
            )
        at_least = at_most = exactly
    return CountNodes(targets, at_least, at_most, **kw)


def all_different(*, nodes: Any, states: Any, **kw: Any) -> AllDifferent:
    """No two of ``nodes`` have the same state (``states``: the states they can take)."""
    return AllDifferent(nodes, states, **kw)


def all_equal(*, nodes: Any, states: Any, **kw: Any) -> AllEqual:
    """All of ``nodes`` have the same state (``states``: the states they can take)."""
    return AllEqual(nodes, states, **kw)


__all__ = [
    "LibraryConstraint",
    "SequenceConstraint",
    "Logic",
    "Count",
    "CountNodes",
    "StateAt",
    "ForbidTransition",
    "InWindow",
    "Precedence",
    "Distinct",
    "Contiguous",
    "AllDifferent",
    "AllEqual",
    "state_count",
    "state_occurs",
    "state_never_occurs",
    "state_at_time",
    "final_state_is",
    "forbid_transition",
    "occurs_in_window",
    "occurs_only_in_window",
    "never_occurs_after",
    "occurs_before",
    "occurs_after",
    "no_repeated_states",
    "states_in_contiguous_blocks",
    "count_nodes_in_state",
    "all_different",
    "all_equal",
    "all_of",
    "any_of",
    "exactly_one_of",
    "negate",
    "implies",
]

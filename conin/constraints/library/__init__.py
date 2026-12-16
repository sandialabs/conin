"""Ready-made constraints, written once for every constraint family.

Each function returns a :class:`LibraryConstraint`, a description of the
constraint that is not tied to a family; :meth:`LibraryConstraint.to` writes
it in one::

    count("h0", lb=10, ub=12).to("smoek")

The constraints on a sequence (``count``, ``state_at``, ``forbid_transition``,
the windows and the precedences) constrain the states of one node over time:
``("H", t)`` by default, the hidden states of an HMM; ``node=`` names another
node of a DBN, and ``times=`` gives the time steps explicitly (for a Bayesian
or Markov network whose nodes are ``(node, i)``).  They take the
``"oracle"``, ``"factor_oracle"``, ``"recursive"``, ``"smoek"`` and (when they
don't depend on the time step) ``"mvr"`` families.  The constraints on
several nodes (``count_nodes``, ``all_different``, ``all_equal``) take
``"factor_oracle"`` and ``"smoek"``; smoek constraints also work with the
pyomo and toulbar2 methods.

``all_of``, ``any_of``, ``one_of``, ``negate`` and ``implies`` (or ``&``,
``|``, ``^`` and ``~``) combine library constraints into another one; see
:class:`Logic` for the families a combination takes.
"""

from typing import Any

from .base import LibraryConstraint
from .counts import Count, CountNodes
from .logic import Logic, all_of, any_of, implies, negate, one_of
from .nodes import AllDifferent, AllEqual
from .sequence import SequenceConstraint
from .temporal import (
    Contiguous,
    Distinct,
    ForbidTransition,
    InWindow,
    Precedence,
    StateAt,
)


def count(state: Any, lb: int | None = None, ub: int | None = None, **kw: Any) -> Count:
    """The number of time steps where the node is ``state`` is in ``[lb, ub]``."""
    return Count(state, lb, ub, **kw)


def at_least(state: Any, n: int, **kw: Any) -> Count:
    """``state`` at ``n`` or more time steps."""
    return Count(state, n, None, **kw)


def at_most(state: Any, n: int, **kw: Any) -> Count:
    """``state`` at ``n`` or fewer time steps."""
    return Count(state, None, n, **kw)


def exactly(state: Any, n: int, **kw: Any) -> Count:
    """``state`` at exactly ``n`` time steps."""
    return Count(state, n, n, **kw)


def appears(state: Any, **kw: Any) -> Count:
    """``state`` at one time step or more."""
    return Count(state, 1, None, name=kw.pop("name", f"appears({state!r})"), **kw)


def never(state: Any, **kw: Any) -> Count:
    """``state`` at no time step."""
    return Count(state, None, 0, name=kw.pop("name", f"never({state!r})"), **kw)


def state_at(state: Any, t: int, **kw: Any) -> StateAt:
    """``state`` at time step ``t`` (counted from the first, 0; -1 is the last)."""
    return StateAt(state, t, **kw)


def final_state(state: Any, **kw: Any) -> StateAt:
    """``state`` at the last time step."""
    return StateAt(state, -1, name=kw.pop("name", f"final_state({state!r})"), **kw)


def forbid_transition(source: Any, target: Any, **kw: Any) -> ForbidTransition:
    """Never ``source`` at one time step and ``target`` at the next."""
    return ForbidTransition(source, target, **kw)


def only_in_window(
    state: Any, lower: int = 0, upper: int | None = None, **kw: Any
) -> InWindow:
    """``state`` only at the time steps ``lower..upper-1``."""
    return InWindow(state, lower, upper, mode="only", **kw)


def in_window(
    state: Any, lower: int = 0, upper: int | None = None, **kw: Any
) -> InWindow:
    """``state`` at least once at the time steps ``lower..upper-1``."""
    return InWindow(state, lower, upper, mode="at_least_once", **kw)


def always_before(first: Any, second: Any, **kw: Any) -> Precedence:
    """No ``first`` after the first ``second``."""
    return Precedence(first, second, kind="always_before", **kw)


def always_after(first: Any, second: Any, **kw: Any) -> Precedence:
    """No ``first`` before the last ... (``always_before(second, first)``)."""
    return Precedence(
        second,
        first,
        kind="always_before",
        name=kw.pop("name", f"always_after({first!r},{second!r})"),
        **kw,
    )


def once_before(first: Any, second: Any, **kw: Any) -> Precedence:
    """If ``second`` occurs, ``first`` occurs before its first occurrence."""
    return Precedence(first, second, kind="once_before", **kw)


def once_after(first: Any, second: Any, **kw: Any) -> Precedence:
    """If ``second`` occurs, ``first`` occurs after its first occurrence."""
    return Precedence(first, second, kind="once_after", **kw)


def distinct(states: Any = None, **kw: Any) -> Distinct:
    """A different state at every time step (``states``: needed for smoek)."""
    return Distinct(states, **kw)


def contiguous(**kw: Any) -> Contiguous:
    """Each state occurs in one contiguous block of time steps."""
    return Contiguous(**kw)


def count_nodes(
    targets: dict[Any, Any], lb: int | None = None, ub: int | None = None, **kw: Any
) -> CountNodes:
    """The number of nodes ``v`` of ``targets`` with state ``targets[v]`` is in ``[lb, ub]``."""
    return CountNodes(targets, lb, ub, **kw)


def all_different(nodes: Any, states: Any, **kw: Any) -> AllDifferent:
    """No two of ``nodes`` have the same state (``states``: their states)."""
    return AllDifferent(nodes, states, **kw)


def all_equal(nodes: Any, states: Any, **kw: Any) -> AllEqual:
    """All of ``nodes`` have the same state (``states``: their states)."""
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
    "count",
    "at_least",
    "at_most",
    "exactly",
    "appears",
    "never",
    "state_at",
    "final_state",
    "forbid_transition",
    "only_in_window",
    "in_window",
    "always_before",
    "always_after",
    "once_before",
    "once_after",
    "distinct",
    "contiguous",
    "count_nodes",
    "all_different",
    "all_equal",
    "all_of",
    "any_of",
    "one_of",
    "negate",
    "implies",
]

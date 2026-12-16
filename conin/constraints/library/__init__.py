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

from .base import LibraryConstraint, Logic
from .constraints import (
    state_count,
    state_occurs,
    state_never_occurs,
    state_at_time,
    final_state_is,
    forbid_transition,
    occurs_in_window,
    occurs_only_in_window,
    never_occurs_after,
    occurs_before,
    occurs_after,
    no_repeated_states,
    states_in_contiguous_blocks,
    count_nodes_in_state,
    all_different,
    all_equal,
)
from .counts import Bounds, Count, CountNodes
from .logic import all_of, any_of, exactly_one_of, implies, negate
from .nodes import AllDifferent, AllEqual
from .sequence import SequenceConstraint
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

__all__ = [
    "LibraryConstraint",
    "SequenceConstraint",
    "Logic",
    "Bounds",
    "Count",
    "CountNodes",
    "StateAt",
    "FinalStateIs",
    "ForbidTransition",
    "OccursInWindow",
    "OccursOnlyInWindow",
    "NeverOccursAfter",
    "OccursBefore",
    "OccursAfter",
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

"""Ready-made constraints, written once for every constraint family.

Each function returns a :class:`LibraryConstraint`, a description of the
constraint that is not tied to a family. Pass it to a constrained model as
it is; each method writes it in a form it can use::

    ConstrainedGraphicalModel(hmm, constraints=[state_count("h0", at_least=10)])

Every option is a keyword argument, so a call says what it constrains.

The constraints on a sequence (the state counts, ``state_at_time``,
``forbid_transition``, the windows and the orderings) constrain the states of
one node over time: ``("H", t)`` by default, the hidden states of an HMM;
``node=`` names another node of a DBN, and ``time_steps=`` gives the time
steps explicitly (for a Bayesian or Markov network whose nodes are
``(node, i)``).  Time steps count from the first one, 0.  A window
``start=s, end=e`` is the time steps ``s, s + 1, ..., e - 1``: ``end`` is
*exclusive*, as in ``range(s, e)``, and ``end=None`` is the end of the
sequence.  They work with every method (``mvr_viterbi`` needs them not to
depend on the time step, and ``integer_program`` and ``toulbar2`` can't use
``states_in_contiguous_blocks``).  The constraints on several nodes
(``count_nodes_in_state``, ``all_different``, ``all_equal``) work with every
method but ``mvr_viterbi``.

:func:`conin.constraints.And`, ``Or``, ``Xor``, ``Not`` and ``Implies``
combine library constraints into another one, and with constraints of a
family into a constraint of that family.
"""

from .base import LibraryConstraint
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
]

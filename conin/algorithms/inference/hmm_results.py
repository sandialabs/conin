"""Shape the results of HMM MAP queries.

The HMM queries return the hidden states as a list, or as a dict keyed by time
step when the observations were given as a dict.
"""

from collections.abc import Callable
from typing import Any

import munch

from conin.algorithms.inference.results import RawMapResults
from conin.representations.unrolled import unrolled_evidence


def key_solutions_by_time(raw: RawMapResults) -> RawMapResults:
    """Make the ``states`` of every solution a dict keyed by time step."""
    return raw.map_states(lambda s: dict(enumerate(s.states)))


def hidden_states_from_unrolled(
    raw: RawMapResults, *, start: int, stop: int, keyed_by_time: bool
) -> RawMapResults:
    """Make the ``states`` of every solution the hidden states ``("H", t)`` of the unrolled DBN.

    The states at the times ``start..stop`` become a list, or a dict keyed by
    time step if ``keyed_by_time``.
    """
    times = range(start, stop + 1)
    if keyed_by_time:
        return raw.map_states(lambda s: {t: s.states["H", t] for t in times})
    return raw.map_states(lambda s: [s.states["H", t] for t in times])


def solve_unrolled_hmm(
    solve: Callable[[Any, munch.Munch], RawMapResults], repn: Any, q: munch.Munch
) -> RawMapResults:
    """Solve an HMM query as a query on its unrolled DBN.

    ``repn`` is the representation of an HMM unrolled over
    ``repn.start..repn.stop`` and ``solve(repn, q)`` the solver of its
    backend.  The observations ``q.observed`` become the evidence
    ``{("E", t): o}`` of the unrolled DBN, and the hidden states ``("H", t)``
    of each solution become its ``states`` (a dict keyed by time step if the
    evidence ``q.evidence`` was a dict).
    """
    start, stop = repn.start, repn.stop
    dbn_query = munch.Munch(q, evidence=unrolled_evidence(q.observed, start, stop))
    raw = solve(repn, dbn_query)
    return hidden_states_from_unrolled(
        raw, start=start, stop=stop, keyed_by_time=isinstance(q.evidence, dict)
    )

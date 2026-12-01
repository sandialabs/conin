"""Shape the results of HMM MAP queries.

The HMM queries return the hidden states as a list, or as a dict keyed by time
step when the observations were given as a dict.
"""

from collections.abc import Callable
from typing import Any

import munch

from conin.representations.unrolled import unrolled_evidence


def key_solutions_by_time(results: munch.Munch) -> munch.Munch:
    """Make the ``states`` of every solution a dict keyed by time step."""
    for soln in results.solutions:
        soln.states = {i: v for i, v in enumerate(soln.states)}
    return results


def hidden_states_from_unrolled(
    results: munch.Munch, *, start: int, stop: int, keyed_by_time: bool
) -> munch.Munch:
    """Set the ``states`` of every solution to the hidden states ``("H", t)`` of the unrolled DBN.

    The states at the times ``start..stop`` become a list, or a dict keyed by
    time step if ``keyed_by_time``.
    """
    times = range(start, stop + 1)
    for soln in results.solutions:
        states = soln.states
        if keyed_by_time:
            soln.states = {t: states["H", t] for t in times}
        else:
            soln.states = [states["H", t] for t in times]
    return results


def solve_unrolled_hmm(
    solve: Callable[[Any, munch.Munch], munch.Munch], repn: Any, q: munch.Munch
) -> munch.Munch:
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
    results = solve(repn, dbn_query)
    return hidden_states_from_unrolled(
        results, start=start, stop=stop, keyed_by_time=isinstance(q.evidence, dict)
    )

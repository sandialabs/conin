from typing import Any


from conin.algorithms.inference.hmm_a_star import hmm_a_star
from conin.algorithms.inference.results import (
    RawMapResults,
)
from conin.representations.matvec import MatVecHMMRepresentation
from conin.representations.oracle import OracleHMMRepresentation
from conin.util.progress import QUIET, Progress


def a_star_(
    *,
    observed: list[int],
    oracle: OracleHMMRepresentation | None = None,
    hmm: MatVecHMMRepresentation | None = None,
    num_solutions: int = 1,
    max_iterations: int | None = None,
    max_time: float | None = None,
    max_prefixes: int | None = None,
    progress: Progress = QUIET,
) -> RawMapResults:
    """A* search on internal indices, with optional oracle feasibility checks.

    Parameters:
        observed (list): The internal indices of the observed states
        oracle (OracleHMMRepresentation, optional): The feasibility checks
            (``representation("oracle")`` of a constrained HMM). A prefix is
            extended by a state only if ``oracle.partial_is_feasible`` accepts
            the extended prefix, and a full sequence is a solution only if
            ``oracle.is_feasible`` accepts it.
        hmm (MatVecHMMRepresentation): The HMM parameters
            (``representation("matvec")`` of the HMM; ``oracle.hmm`` if omitted)

    Returns:
        RawMapResults: The unfinished result
        (:func:`~conin.algorithms.inference.results.finish` makes the
        ``MapQueryResults``); the ``states`` of the solutions are tuples of
        internal indices and their ``log_potential`` is the search score.
    """
    if hmm is None:
        if oracle is None:
            raise TypeError("a_star_ needs oracle or hmm")
        hmm = oracle.hmm

    checks: dict[str, Any]
    if oracle is None:
        checks = {}
    else:
        # No search state: every prefix is its own node.
        checks = dict(
            feasible_partial=lambda state, seq, T: oracle.partial_is_feasible(
                T=T, seq=seq
            ),
            feasible=lambda state, seq: oracle.is_feasible(seq),
        )
    return hmm_a_star(
        hmm,
        observed,
        num_solutions=num_solutions,
        max_iterations=max_iterations,
        max_time=max_time,
        max_prefixes=max_prefixes,
        progress=progress,
        **checks,
    )


def _a_star(
    oracle: OracleHMMRepresentation,
    *,
    observed: list[Any],
    num_solutions: int = 1,
    max_iterations: int | None = None,
    max_time: float | None = None,
    max_prefixes: int | None = None,
    progress: Progress = QUIET,
) -> RawMapResults:
    """``map_query(method="a_star")`` on an ``"oracle"`` representation (external labels, unscored).

    ``max_iterations`` limits the number of prefixes expanded, ``max_time``
    the time in seconds, and ``max_prefixes`` the number of prefixes kept in
    the open set (which bounds the memory); ``termination_condition`` names
    the limit that stopped the search.
    """
    matvec = oracle.hmm
    oracle_checks = oracle if oracle.constraints else None

    observed_ = [matvec.observable_to_internal[o] for o in observed]
    raw = a_star_(
        observed=observed_,
        oracle=oracle_checks,
        hmm=matvec,
        num_solutions=num_solutions,
        max_iterations=max_iterations,
        max_time=max_time,
        max_prefixes=max_prefixes,
        progress=progress,
    )

    # Convert internal indices back to external labels
    return raw.map_states(lambda sol: [matvec.hidden_states[h] for h in sol.states])

from typing import Any


from conin.algorithms.inference.hmm_a_star import hmm_a_star
from conin.algorithms.inference.results import (
    RawMapResults,
)
from conin.representations.matvec import MatVecHMMRepresentation
from conin.representations.recursive import RecursiveHMMRepresentation
from conin.util.progress import QUIET, Progress


def _recursive_a_star(
    constraint: RecursiveHMMRepresentation,
    *,
    observed: list[Any],
    num_solutions: int = 1,
    progress: Progress = QUIET,
    max_iterations: int | None = None,
    max_time: float | None = None,
    max_prefixes: int | None = None,
) -> RawMapResults:
    """``map_query(method="a_star")`` on a ``"recursive"`` representation (unscored)."""
    matvec = MatVecHMMRepresentation(constraint.model)
    h2e = matvec.hidden_states
    observed_ = [matvec.observable_to_internal[o] for o in observed]
    raw = hmm_a_star(
        matvec,
        observed_,
        initial=lambda h: constraint.initial(h2e[h]),
        update=lambda state, h: constraint.update(state, h2e[h]),
        feasible_partial=lambda state, seq, T: constraint.feasible_partial(
            state, len(seq), T
        ),
        feasible=lambda state, seq: constraint.feasible(state),
        merge=True,
        num_solutions=num_solutions,
        max_iterations=max_iterations,
        max_time=max_time,
        max_prefixes=max_prefixes,
        progress=progress,
    )

    # Convert internal indices back to external labels
    return raw.map_states(lambda sol: [h2e[h] for h in sol.states])

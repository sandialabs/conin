from typing import Any


from conin.constrained_models import ConstrainedGraphicalModel
from conin.graphical_models import HiddenMarkovModel
from conin.graphical_models.assignments import TimeSequence, as_sequence
from conin.algorithms.inference.hmm_a_star import hmm_a_star
from conin.algorithms.inference.results import (
    MapQueryResults,
    RawMapResults,
    finish,
    hmm_scorer,
)
from conin.representations.matvec import MatVecHMMRepresentation
from conin.representations.recursive import RecursiveHMMRepresentation


def recursive_a_star(
    *,
    hmm: HiddenMarkovModel | ConstrainedGraphicalModel,
    observed: TimeSequence,
    num_solutions: int = 1,
    debug: bool = False,
    max_iterations: int | None = None,
    max_time: float | None = None,
    max_prefixes: int | None = None,
) -> MapQueryResults:
    """A* search for the most likely hidden states under recursive constraints.

    The same search as :func:`conin.algorithms.inference.oracle.a_star`, but prefixes
    with the same ``(last hidden state, length, constraint state)`` form one
    search node, which is expanded at most ``num_solutions`` times. The
    solutions are still the ``num_solutions`` most likely feasible sequences.

    Parameters
    ----------
    hmm : HiddenMarkovModel or ConstrainedGraphicalModel (of an HMM)
        The model.  Its constraints must be :class:`~conin.constraints.RecursiveConstraint`
        objects (or none); other families raise ``InvalidInputError``.
    observed : list
        Observed labels: a non-empty list or tuple (or a dict keyed by
        ``0..T-1``); anything else raises ``InvalidInputError``.
    num_solutions : int, optional
        Number of solutions to find.
    debug : bool, optional
        Print progress every 100 iterations.
    max_iterations : int, optional
        Maximum number of iterations.
    max_time : float, optional
        Maximum time in seconds.
    max_prefixes : int, optional
        Maximum number of prefixes in the open set, which bounds the memory
        the search uses.

    Returns
    -------
    MapQueryResults
        ``solution`` (``None`` if no solution was found), ``solutions``,
        ``status``, ``termination_condition``, ``termination_message`` and
        ``solve_time``; each solution has
        ``states`` (the hidden states), ``log_potential``
        (``log P(hidden, observed)``) and ``solver_objective`` (``None``).
        See :mod:`conin.algorithms.inference.results`.
    """
    cmodel = ConstrainedGraphicalModel.ensure(hmm, HiddenMarkovModel)
    constraint = cmodel.representation("recursive")
    observed = as_sequence(observed, "observed sequence")
    raw = _recursive_a_star(
        constraint,
        observed=observed,
        num_solutions=num_solutions,
        debug=debug,
        max_iterations=max_iterations,
        max_time=max_time,
        max_prefixes=max_prefixes,
    )
    return finish(raw, hmm_scorer(constraint.model, observed))


def _recursive_a_star(
    constraint: RecursiveHMMRepresentation,
    *,
    observed: list[Any],
    num_solutions: int = 1,
    debug: bool = False,
    max_iterations: int | None = None,
    max_time: float | None = None,
    max_prefixes: int | None = None,
) -> RawMapResults:
    """:func:`recursive_a_star` on a ``"recursive"`` representation (unscored)."""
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
        debug=debug,
    )

    # Convert internal indices back to external labels
    return raw.map_states(lambda sol: [h2e[h] for h in sol.states])

from collections.abc import Iterable, Mapping, Sequence
from typing import Annotated, Any

from pydantic import Field

from conin.exceptions import InvalidInputError
from conin.graphical_models import HiddenMarkovModel
from conin.options.arguments import validated

from .helpers import convert_to_simulations

_Tolerance = Annotated[float, Field(ge=0, allow_inf_nan=False)]


@validated(
    skip=("simulations", "hidden", "observed", "hidden_states", "observable_states")
)
def supervised_learning(
    *,
    hidden: Sequence[Sequence[Any]] | None = None,
    observed: Sequence[Sequence[Any]] | None = None,
    simulations: Iterable[Any] | None = None,
    hidden_states: Sequence[Any],
    observable_states: Sequence[Any],
    start_tolerance: _Tolerance = 1e-4,
    transition_tolerance: _Tolerance = 1e-4,
    emission_tolerance: _Tolerance = 1e-4,
    transition_prior: Mapping[tuple[Any, Any], float] | None = None,
    emission_prior: Mapping[tuple[Any, Any], float] | None = None,
) -> HiddenMarkovModel:
    """Estimate an HMM from labelled sequences (hidden and observed states known).

    The start, transition and emission probabilities are the counts in the
    data, normalised, after adding a small tolerance to every count (so that
    an event the data does not show keeps a nonzero probability).

    Parameters
    ----------
    hidden, observed : list of lists
        The hidden and the observed states of each sequence (the same
        lengths).  Give either these or ``simulations``.
    simulations : list, optional
        The sequences as records with ``hidden`` and ``observed`` (see
        :func:`~conin.algorithms.learning.convert_to_simulations`).
    hidden_states, observable_states : list
        All the states of the HMM, including those the data does not show.
    start_tolerance, transition_tolerance, emission_tolerance : float, optional
        Added to each count before normalising (default ``1e-4``; ``0``
        gives the raw frequencies).
    transition_prior, emission_prior : dict, optional
        ``{(state, next_state): p}`` and ``{(state, label): p}``: the row of
        a hidden state that the data never leaves (or never emits from), in
        place of the uniform row.  Entries left out are ``0``.

    Returns
    -------
    HiddenMarkovModel

    Raises
    ------
    InvalidInputError
        If ``hidden_states`` or ``observable_states`` is empty, if not
        exactly one of ``simulations`` and ``hidden``/``observed`` is given,
        if there are no sequences and ``start_tolerance`` is ``0``, for a
        negative or non-finite tolerance, or (from ``HiddenMarkovModel``) for
        a prior row that does not sum to 1.
    TypeError
        For an unknown keyword argument.
    """
    if (simulations is None) == (hidden is None and observed is None):
        raise InvalidInputError(
            "supervised_learning takes either hidden= and observed= or "
            "simulations=, not both or neither"
        )
    if simulations is None:
        if hidden is None or observed is None:
            raise InvalidInputError(
                "supervised_learning needs both hidden= and observed="
            )
        if len(hidden) != len(observed):
            raise InvalidInputError(
                f"hidden has {len(hidden)} sequences but observed has {len(observed)}"
            )
        simulations = convert_to_simulations(
            hidden_list=list(hidden), observed_list=list(observed)
        )
    simulations = list(simulations)
    if hidden_states is None or len(hidden_states) == 0:
        raise InvalidInputError("No hidden states specified")
    if observable_states is None or len(observable_states) == 0:
        raise InvalidInputError("No observable states specified")
    #
    # Estimate starting probabilities
    #
    start_probs = {i: start_tolerance for i in hidden_states}
    for sim in simulations:
        start_probs[sim.hidden[0]] += 1

    total = sum(start_probs.values())
    if total == 0.0:
        raise InvalidInputError(
            "There are no simulations and start_tolerance is 0, so the start "
            "probabilities cannot be estimated"
        )
    else:
        for i in start_probs:
            start_probs[i] /= total

    #
    # Estimate transition probabilities
    #
    transition_probs = {
        (i, j): transition_tolerance for i in hidden_states for j in hidden_states
    }
    rowsum = {i: transition_tolerance * len(hidden_states) for i in hidden_states}
    for sim in simulations:
        for i, curr in enumerate(sim.hidden):
            if i == 0:
                continue
            prev = sim.hidden[i - 1]
            transition_probs[prev, curr] += 1
            rowsum[prev] += 1

    for i in hidden_states:
        if rowsum[i] == 0.0:
            if transition_prior:
                for j in hidden_states:
                    transition_probs[i, j] = transition_prior.get((i, j), 0.0)
            else:
                # Uniform transition probabilities if we saw no transitions
                # from state i
                for j in hidden_states:
                    transition_probs[i, j] = 1.0 / len(hidden_states)
        else:
            # Normalize transition probabilities from state i
            for j in hidden_states:
                transition_probs[i, j] /= rowsum[i]

    #
    # Estimate emission probabilities
    #
    emission_probs = {
        (i, o): emission_tolerance for i in hidden_states for o in observable_states
    }
    rowsum = {i: emission_tolerance * len(observable_states) for i in hidden_states}
    for sim in simulations:
        for i, curr in enumerate(sim.hidden):
            emission_probs[curr, sim.observed[i]] += 1
            rowsum[curr] += 1

    for i in hidden_states:
        if rowsum[i] == 0.0:
            if emission_prior:
                for o in observable_states:
                    emission_probs[i, o] = emission_prior.get((i, o), 0.0)
            else:
                # Uniform emission probabilities if we saw no emissions from
                # state i
                for o in observable_states:
                    emission_probs[i, o] = 1.0 / len(observable_states)
        else:
            # Normalize emission probabilities from state i
            for o in observable_states:
                emission_probs[i, o] /= rowsum[i]

    return HiddenMarkovModel(
        start_probs=start_probs,
        transition_probs=transition_probs,
        emission_probs=emission_probs,
        hidden_states=hidden_states,
        observable_states=observable_states,
    )

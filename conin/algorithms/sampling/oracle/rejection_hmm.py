"""Rejection sampling of feasible hidden-state sequences."""

from typing import Any

import numpy as np

from conin.constrained_models import ConstrainedGraphicalModel
from conin.exceptions import InvalidInputError

from conin.graphical_models import HiddenMarkovModel
from conin.algorithms.sampling.unconstrained import generate_hidden
from conin.algorithms.sampling.unconstrained.hmm import _hidden_indices
from conin.util import as_rng
from conin.util.misc import RngLike


def rejection_sample_hidden(
    hmm: HiddenMarkovModel | ConstrainedGraphicalModel,
    time_steps: int,
    *,
    max_failures: int = 1000,
    rng: RngLike = None,
) -> list[Any]:
    """Sample a hidden-state sequence that satisfies the oracle and smoek constraints.

    Sequences are drawn from the unconstrained HMM until one is feasible.

    Parameters
    ----------
    hmm : HiddenMarkovModel or ConstrainedGraphicalModel (of an HMM)
        The model; a bare HMM is sampled without constraints.  Its constraints
        must have an ``"oracle"`` representation (no constraints,
        ``"oracle"`` or ``"smoek"`` constraints).
    time_steps : int
        Length of the sequence.
    max_failures : int, optional
        Number of rejected samples allowed: the search gives up when one more
        sample is rejected (at most ``max_failures + 1`` samples are drawn).
    rng : None, int or numpy.random.Generator, optional
        The random generator, or a seed for a new one (see
        :func:`conin.util.as_rng`).

    Returns
    -------
    list
        Feasible sequence of external hidden-state labels.

    Raises
    ------
    RuntimeError
        If more than ``max_failures`` samples are rejected.
    TypeError
        If ``hmm`` is not an HMM or a constrained HMM.
    InvalidInputError
        If ``time_steps`` is negative, or the constraint family has no
        ``"oracle"`` representation.
    """
    rng = as_rng(rng)
    if isinstance(hmm, HiddenMarkovModel):
        # No constraints: every sample is feasible (same random draws).
        return generate_hidden(hmm, time_steps, rng=rng)
    if not hasattr(hmm, "representation") or not isinstance(
        getattr(hmm, "model", None), HiddenMarkovModel
    ):
        raise TypeError(
            "rejection_sample_hidden expects a HiddenMarkovModel or a "
            f"constrained HiddenMarkovModel, got {type(hmm).__name__}"
        )
    repn = hmm.representation("oracle")
    start = repn.hmm.start_vec.tolist()
    transition = repn.hmm.transition_mat.tolist()
    h2e = repn.hmm.hidden_states
    for _ in range(max_failures + 1):
        hidden = _hidden_indices(start, transition, time_steps, rng)
        if repn.is_feasible(hidden):
            return [h2e[h] for h in hidden]
    raise RuntimeError(
        "Failed to generate a feasible hidden state: "
        f"{max_failures + 1} samples were rejected"
    )


def _rejection_sample_posterior(
    cmodel: ConstrainedGraphicalModel,
    observed: list[Any],
    *,
    max_failures: int = 1000,
    rng: RngLike = None,
) -> list[Any]:
    """Sample a feasible hidden-state sequence from ``P(hidden | observed)``.

    Sequences are drawn from the posterior of the unconstrained HMM (forward
    filtering, backward sampling) until one satisfies the constraints, so the
    accepted ones are drawn from the posterior given the constraints too.

    Raises
    ------
    InvalidInputError
        If an observation is not an observable state of the HMM, or the
        observations have probability zero.
    RuntimeError
        If more than ``max_failures`` samples are rejected.
    """
    rng = as_rng(rng)
    repn = cmodel.representation("oracle")
    matvec = repn.hmm
    start = np.asarray(matvec.start_vec, dtype=float)
    transition = np.asarray(matvec.transition_mat, dtype=float)
    emission = np.asarray(matvec.emission_mat, dtype=float)
    try:
        obs = [matvec.observable_to_internal[o] for o in observed]
    except KeyError as e:
        raise InvalidInputError(f"Unknown observable state {e.args[0]!r}") from None

    # filtered[t] = P(hidden_t | observed_0..t)
    filtered = np.empty((len(obs), len(start)))
    weights = start * emission[:, obs[0]]
    for t in range(len(obs)):
        if t > 0:
            weights = (filtered[t - 1] @ transition) * emission[:, obs[t]]
        total = weights.sum()
        if total == 0:
            raise InvalidInputError(
                "The observations have probability zero under the HMM"
            )
        filtered[t] = weights / total

    for _ in range(max_failures + 1):
        hidden = [0] * len(obs)
        hidden[-1] = int(rng.choice(len(start), p=filtered[-1]))
        for t in range(len(obs) - 2, -1, -1):
            weights = filtered[t] * transition[:, hidden[t + 1]]
            hidden[t] = int(rng.choice(len(start), p=weights / weights.sum()))
        if repn.is_feasible(hidden):
            return [matvec.hidden_states[h] for h in hidden]
    raise RuntimeError(
        "Failed to generate a feasible hidden state: "
        f"{max_failures + 1} samples were rejected"
    )

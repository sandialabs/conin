"""Rejection sampling of feasible hidden-state sequences."""

from typing import Any

from conin.constrained_models import ConstrainedGraphicalModel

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

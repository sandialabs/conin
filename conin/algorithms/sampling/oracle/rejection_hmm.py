"""Rejection sampling of feasible hidden-state sequences.

``sample(method="rejection")`` (:func:`conin.algorithms.sampling.sample`)
and ``learn(method="mcem")`` draw from here.
"""

from typing import Any

import numpy as np

from conin.constrained_models import ConstrainedGraphicalModel
from conin.algorithms.sampling.unconstrained.hmm import (
    _filtered,
    _hidden_indices,
    _posterior_indices,
)
from conin.util import as_rng
from conin.util.misc import RngLike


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
        observations have probability zero (``InfeasibleQueryError``).
    RuntimeError
        If more than ``max_failures`` samples are rejected.
    """
    repn = cmodel.representation("oracle")
    accepted, _ = _rejection_draws(
        repn,
        1,
        observed=observed,
        time_steps=None,
        max_failures=max_failures,
        rng=as_rng(rng),
    )
    if not accepted:
        raise RuntimeError(
            "Failed to generate a feasible hidden state: "
            f"{max_failures + 1} samples were rejected"
        )
    return [repn.hmm.hidden_states[h] for h in accepted[0]]


def _rejection_draws(
    repn: Any,
    num_samples: int,
    *,
    observed: list[Any] | None,
    time_steps: int | None,
    max_failures: int,
    rng: np.random.Generator,
) -> tuple[list[list[int]], int]:
    """Draw feasible hidden-state index sequences on the ``"oracle"`` representation ``repn``.

    Proposes from the posterior given ``observed`` (FFBS), or from the prior
    over ``time_steps`` steps without observations, and keeps the draws the
    constraints accept.  Stops at ``num_samples`` accepted draws, or when
    more than ``max_failures`` draws in a row are rejected.  Returns the
    accepted draws and the number of draws made.

    Raises
    ------
    InvalidInputError
        If an observation is not an observable state of the HMM.
    InfeasibleQueryError
        If the observations have probability zero.
    """
    matvec = repn.hmm
    if observed is not None:
        filtered, transition = _filtered(matvec, observed)

        def draw() -> list[int]:
            return _posterior_indices(filtered, transition, rng)

    else:
        start = matvec.start_vec.tolist()
        prior_transition = matvec.transition_mat.tolist()

        def draw() -> list[int]:
            return _hidden_indices(start, prior_transition, time_steps or 0, rng)

    accepted: list[list[int]] = []
    draws = failures = 0
    while len(accepted) < num_samples and failures <= max_failures:
        hidden = draw()
        draws += 1
        if repn.is_feasible(hidden):
            accepted.append(hidden)
            failures = 0
        else:
            failures += 1
    return accepted, draws

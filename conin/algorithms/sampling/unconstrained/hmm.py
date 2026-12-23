"""The HMM sampling kernels of :func:`conin.algorithms.sampling.sample`.

They work on internal state indices and draw from a
:class:`numpy.random.Generator`: forward sampling of the hidden states and
the observations, and forward filtering, backward sampling (FFBS) of the
hidden states given the observations.
"""

from collections.abc import Sequence
from typing import Any

import numpy as np

from conin.exceptions import InfeasibleQueryError, InvalidInputError
from conin.util import Util


def _hidden_indices(
    start: Sequence[float],
    transition: Sequence[Sequence[float]],
    time_steps: int,
    rng: np.random.Generator,
) -> list[int]:
    """Sample ``time_steps`` (at least 1) hidden-state indices."""
    hidden = [Util.sample_from_vec(start, rng)]
    for t in range(time_steps - 1):
        hidden.append(Util.sample_from_vec(transition[hidden[t]], rng))
    return hidden


def _filtered(matvec: Any, observed: Sequence[Any]) -> tuple[np.ndarray, np.ndarray]:
    """Forward filtering of the observations ``observed`` (labels) on the ``"matvec"`` HMM.

    Returns ``(filtered, transition)``: ``filtered[t]`` is
    ``P(hidden_t | observed_0..t)``, and ``transition`` the transition
    matrix, both as arrays.

    Raises
    ------
    InvalidInputError
        If an observation is not an observable state of the HMM.
    InfeasibleQueryError
        If the observations have probability zero.
    """
    start = np.asarray(matvec.start_vec, dtype=float)
    transition = np.asarray(matvec.transition_mat, dtype=float)
    emission = np.asarray(matvec.emission_mat, dtype=float)
    try:
        obs = [matvec.observable_to_internal[o] for o in observed]
    except KeyError as e:
        raise InvalidInputError(f"Unknown observable state {e.args[0]!r}") from None
    filtered = np.empty((len(obs), len(start)))
    weights = start * emission[:, obs[0]]
    for t in range(len(obs)):
        if t > 0:
            weights = (filtered[t - 1] @ transition) * emission[:, obs[t]]
        total = weights.sum()
        if total == 0:
            raise InfeasibleQueryError(
                "The observations have probability zero under the HMM"
            )
        filtered[t] = weights / total
    return filtered, transition


def _posterior_indices(
    filtered: np.ndarray, transition: np.ndarray, rng: np.random.Generator
) -> list[int]:
    """Backward sampling: draw hidden-state indices from ``P(hidden | observed)``."""
    T, K = filtered.shape
    hidden = [0] * T
    hidden[-1] = int(rng.choice(K, p=filtered[-1]))
    for t in range(T - 2, -1, -1):
        weights = filtered[t] * transition[:, hidden[t + 1]]
        hidden[t] = int(rng.choice(K, p=weights / weights.sum()))
    return hidden


def _observed_indices(
    emission: Sequence[Sequence[float]], hidden: list[int], rng: np.random.Generator
) -> list[int]:
    """Sample one observed-state index per hidden-state index."""
    return [Util.sample_from_vec(emission[h], rng) for h in hidden]

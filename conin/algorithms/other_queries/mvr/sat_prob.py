"""
Satisfaction-probability inference over the augmented chain. Computes the probability
that a designated target MVR is satisfied, conditioned on the observations and on every
other constraint being satisfied.
"""

from collections.abc import Sequence
from typing import Any, Literal, overload

import torch

from conin.options.arguments import validated
from conin.constrained_models import ConstrainedGraphicalModel
from conin.exceptions import InfeasibleQueryError
from conin.graphical_models import HiddenMarkovModel

from conin.algorithms.util.mvr_kernels import (
    ACCUM_DTYPE,
    Device,
    _build_sumprod_ctx,
    _initial_sumprod_message,
    _model_parts,
    _sum_step,
)
from .sat_time import _detach_target, _resolve_target, _split_on_target

# ======================================================================
# Helpers
# ======================================================================


def _branch_weights(ctx: dict[str, Any], target: int, b: int) -> torch.Tensor:
    """Log weight of the target holding at ``b`` and of it failing there, as a ``(2,)``."""
    log_P = _initial_sumprod_message(ctx)
    log_norm = torch.zeros((), dtype=ACCUM_DTYPE, device=ctx["device"])

    for t in range(ctx["T"]):
        if t:
            log_P = _sum_step(ctx, log_P, t)

        # Split into the batch axis rather than close the window; the suffix weighs
        # the two branches apart.
        if t == b:
            log_P = torch.cat(_split_on_target(ctx, log_P, t, target), dim=0)

        shift = log_P.max()

        # The branches partition the lattice, so both dying means the rest is infeasible.
        if not torch.isfinite(shift):
            raise InfeasibleQueryError(f"No feasible augmented path at time {t}.")

        log_norm = log_norm + shift
        log_P = log_P - shift

    return torch.logsumexp(log_P.reshape(2, -1), dim=1).to(ACCUM_DTYPE) + log_norm


# ======================================================================
# Satisfaction Probability
# ======================================================================


@overload
def mvr_satisfaction_probability(
    model: HiddenMarkovModel | ConstrainedGraphicalModel,
    observed: Sequence[Any] | dict[int, Any],
    *,
    target: int | str | None = ...,
    time_horizon: int | None = ...,
    dtype: torch.dtype = ...,
    device: Device = ...,
    return_log_weights: Literal[False] = ...,
) -> float: ...


@overload
def mvr_satisfaction_probability(
    model: HiddenMarkovModel | ConstrainedGraphicalModel,
    observed: Sequence[Any] | dict[int, Any],
    *,
    target: int | str | None = ...,
    time_horizon: int | None = ...,
    dtype: torch.dtype = ...,
    device: Device = ...,
    return_log_weights: Literal[True],
) -> tuple[float, torch.Tensor]: ...


@validated(skip=("target",))
def mvr_satisfaction_probability(
    model: HiddenMarkovModel | ConstrainedGraphicalModel,
    observed: Sequence[Any] | dict[int, Any],
    *,
    target: int | str | None = None,
    time_horizon: int | None = None,
    dtype: torch.dtype = torch.float64,
    device: "str | torch.device" = "cpu",
    return_log_weights: bool = False,
) -> float | tuple[float, torch.Tensor]:
    """Probability that a target MVR is satisfied.

    Computes the ``w`` array:

        w[True/False]  = P(observed, other constraints satisfied, target's evl is True/False at b)

    Then, normalizes ``w`` to return:

        ``probs``: P(evl is True/False | observed, other constraints satisfied)

    where ``b`` ends the target's ``time_range`` and defaults to the last time
    step. Every constraint other than the target is enforced as usual.

    That is NOT "satisfied at some time in ``[a, b]``". For that, pass
    ``mvr_already_satisfied(target)``, whose accept state is absorbing.

    Parameters
    ----------
    model : HiddenMarkovModel or ConstrainedGraphicalModel (of an HMM)
        Hidden Markov model with ``"mvr"`` constraints (a bare HMM has none).
        The MVRs come from its ``"mvr"`` representation.
    observed : list or dict
        Observed sequence in external observed-state labels, either a dense list
        timed by position or a sparse ``{time: label}`` map.
    target : int or str, optional
        Index into the model's constraints (negative allowed) or an MVR ``name``. A
        name matching no constraint, or more than one, raises.  May be omitted
        if the model has a single constraint.
    time_horizon : int, optional
        Number of time steps. Defaults to ``len(observed)`` for a dense list and is
        required for a map.
    dtype : torch.dtype, optional
        Floating dtype for torch tensors. Defaults to ``float64``, as in
        ``mvr_satisfaction_time``.
    device : str or torch.device, optional
        Torch device.
    return_log_weights : bool, optional
        If ``True``, also return the unnormalized log weights.

    Returns
    -------
    prob : float
        Probability that the target is satisfied.
    log_weights : torch.Tensor, optional
        ``(2,)`` unnormalized log weights ``[satisfied, violated]``, in ``float64``.
    """
    hmm, constraints = _model_parts(model)
    target = _resolve_target(constraints, target)

    ctx = _build_sumprod_ctx(
        hmm,
        constraints,
        observed,
        time_horizon=time_horizon,
        dtype=dtype,
        device=device,
    )

    _, b = _detach_target(ctx, target)

    log_w = _branch_weights(ctx, target, b)
    prob = float((log_w[0] - torch.logsumexp(log_w, dim=0)).exp())

    if return_log_weights:
        return prob, log_w

    return prob

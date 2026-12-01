import math
from typing import Any

import numpy as np
import torch

from conin.constrained_models import ConstrainedGraphicalModel
from conin.graphical_models import HiddenMarkovModel
from conin.exceptions import InfeasibleQueryError
from conin.representations.mvr import MVRHMMRepresentation

from conin.algorithms.util.mvr_kernels import (
    ACCUM_DTYPE,
    NEG_INF,
    _apply_closing_evl,
    _build_augmented_axes,
    _build_mvr_factor_info,
    _decode_dynamic_augmented_path,
    _flat_ini_index,
    _hmm_to_torch,
    _maxplus_step,
    _resolve_emit_weights,
)

# ======================================================================
# Viterbi
# ======================================================================


def mvr_viterbi(
    model: HiddenMarkovModel | ConstrainedGraphicalModel,
    observed: list[Any] | dict[int, Any],
    *,
    time_horizon: int | None = None,
    dtype: Any = torch.float32,
    device: Any = "cpu",
    return_augmented: bool = True,
    return_score: bool = False,
) -> list[Any] | tuple[Any, ...]:
    """Most likely hidden path satisfying every MVR constraint.

    Each MVR is enforced over ``[a_i, b_i]``, taken from its ``time_range`` and
    defaulting to ``[0, T - 1]``: initialized at ``a_i``, evaluated at ``b_i``,
    and absent otherwise.

    Raises ``InfeasibleQueryError`` (an ``InvalidInputError``) if no feasible
    path exists, naming the time at which the lattice died;
    ``map_query(method="mvr_viterbi")`` returns its no-solution result
    instead.

    Parameters
    ----------
    model : HiddenMarkovModel or ConstrainedGraphicalModel (of an HMM)
        Hidden Markov model with ``"mvr"`` constraints (a bare HMM has none).
        The MVRs come from its ``"mvr"`` representation.
    observed : list or dict
        Observed sequence in external observed-state labels, either a dense
        list timed by position or a sparse ``{time: label}`` map. A time with
        no observation stays in the chain, scored by its transition alone.
    time_horizon : int, optional
        Number of time steps to infer over. Defaults to ``len(observed)`` for a
        dense list and is required for a map. It may exceed the number of
        observations -- but an MVR with no ``time_range`` then defaults to
        ``[0, time_horizon - 1]``, so it is enforced over the extended horizon
        rather than merely the observed span.
    dtype : torch.dtype, optional
        Floating dtype for torch tensors. ``float32`` is ample in log space.
    device : str or torch.device, optional
        Torch device.
    return_augmented : bool, optional
        If ``True``, also return the decoded augmented path.
    return_score : bool, optional
        If ``True``, also return the log probability of the best path.

    Returns
    -------
    hidden_path : list
        Most likely feasible hidden-state path in external labels.
    augmented_path : list[dict], optional
        Returned when ``return_augmented`` is ``True``.
    best_logprob : float, optional
        Returned when ``return_score`` is ``True``.
    """
    return _mvr_viterbi(
        ConstrainedGraphicalModel.ensure(model, HiddenMarkovModel).representation(
            "mvr"
        ),
        observed,
        time_horizon=time_horizon,
        dtype=dtype,
        device=device,
        return_augmented=return_augmented,
        return_score=return_score,
    )


def _mvr_viterbi(
    repn: MVRHMMRepresentation,
    observed: list[Any] | dict[int, Any],
    *,
    time_horizon: int | None = None,
    dtype: Any = torch.float32,
    device: Any = "cpu",
    return_augmented: bool = True,
    return_score: bool = False,
) -> list[Any] | tuple[Any, ...]:
    """:func:`mvr_viterbi` on an ``"mvr"`` representation."""
    matvec, constraints = repn.matvec, list(repn.mvrs)

    log_start_vec, log_transition_mat, log_emission_mat = _hmm_to_torch(
        matvec,
        log=True,
        dtype=dtype,
        device=device,
    )

    T, log_emit_weights, _ = _resolve_emit_weights(
        matvec,
        log_emission_mat,
        observed,
        time_horizon,
        log=True,
    )

    K = int(log_start_vec.shape[0])

    mvr_infos = [
        _build_mvr_factor_info(
            mvr,
            T,
            log=True,
            dtype=dtype,
            device=device,
        )
        for mvr in constraints
    ]

    active_by_time, dims_by_time, shapes = _build_augmented_axes(K, T, mvr_infos)

    # log_transition_mat is indexed [h_prev, h_curr]
    log_transition_t = log_transition_mat.transpose(0, 1).contiguous()

    backptr: list[Any] = []
    # Kept on device and read once at the end; the per-step host sync is the check below.
    log_score = torch.zeros((), dtype=ACCUM_DTYPE, device=device)

    # Initialization at t = 0.
    active_0 = active_by_time[0]
    dims_0 = dims_by_time[0]
    total_0 = math.prod(dims_0)

    flat_ini = _flat_ini_index(K, mvr_infos, active_0, dims_0, device)

    V_prev = torch.full(
        (K, total_0),
        NEG_INF,
        dtype=dtype,
        device=device,
    )
    V_prev[torch.arange(K, device=device), flat_ini] = (
        log_start_vec + log_emit_weights[0]
    )
    V_prev = _apply_closing_evl(
        V_prev.reshape(shapes[0]), 0, mvr_infos, active_0, log=True
    )

    scale = V_prev.max()

    if not torch.isfinite(scale):
        raise InfeasibleQueryError("No feasible augmented path at time 0.")

    log_score = log_score + scale
    V_prev = V_prev - scale

    # Forward pass.
    for t in range(1, T):
        V_curr, step_backptr = _maxplus_step(
            V_prev,
            t,
            K=K,
            mvr_infos=mvr_infos,
            prev_active=active_by_time[t - 1],
            curr_active=active_by_time[t],
            prev_dims=dims_by_time[t - 1],
            curr_dims=dims_by_time[t],
            log_transition_t=log_transition_t,
            log_emit_t=log_emit_weights[t],
            dtype=dtype,
            device=device,
        )

        backptr.append(step_backptr)

        scale = V_curr.max()

        if not torch.isfinite(scale):
            raise InfeasibleQueryError(f"No feasible augmented path at time {t}.")

        log_score = log_score + scale
        V_prev = V_curr - scale

    # V_prev is shifted to a maximum of 0, leaving no residual scale.
    log_score = float(log_score)

    final_flat = int(torch.argmax(V_prev).item())
    final_idx = tuple(int(x) for x in np.unravel_index(final_flat, shapes[T - 1]))

    # Backtracking.
    augmented_index_path = [final_idx]
    curr_idx = final_idx

    for t in range(T - 1, 0, -1):
        prev_flat = int(backptr[t - 1][curr_idx].item())
        prev_idx = tuple(int(x) for x in np.unravel_index(prev_flat, shapes[t - 1]))

        augmented_index_path.append(prev_idx)
        curr_idx = prev_idx

    augmented_index_path.reverse()

    hidden_path = [matvec.hidden_states[aug_idx[0]] for aug_idx in augmented_index_path]

    if return_augmented:
        augmented_path = _decode_dynamic_augmented_path(
            augmented_index_path,
            active_by_time,
            mvr_infos,
        )

        if return_score:
            return hidden_path, augmented_path, log_score

        return hidden_path, augmented_path

    if return_score:
        return hidden_path, log_score

    return hidden_path

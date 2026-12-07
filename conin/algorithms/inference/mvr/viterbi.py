import math
from typing import Any, cast

import numpy as np
import torch
from numpy.typing import ArrayLike

from conin.constrained_models import ConstrainedGraphicalModel
from conin.graphical_models import HiddenMarkovModel
from conin.constraints.mvr import BaseMVR, HomMVR
from conin.exceptions import InfeasibleQueryError, InvalidInputError
from conin.representations.matvec import MatVecHMMRepresentation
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
    _validate_time_range,
)
from conin.algorithms.util.mvr_reachable import (
    fits_reachable_lattice,
    reachable_lattice,
    reachable_viterbi,
)

# ======================================================================
# Viterbi
# ======================================================================


def mvr_viterbi(
    model: HiddenMarkovModel | ConstrainedGraphicalModel,
    observed: list[Any] | dict[int, Any] | None = None,
    *,
    log_emissions: ArrayLike | None = None,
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
    observed : list or dict, optional
        Observed sequence in external observed-state labels, either a dense
        list timed by position or a sparse ``{time: label}`` map. A time with
        no observation stays in the chain, scored by its transition alone.
        Give either ``observed`` or ``log_emissions``.
    log_emissions : array_like, optional
        The emission term itself, instead of ``observed``: a ``(T, K)`` array
        whose entry ``[t, k]`` is the log-likelihood of the observation at
        time ``t`` given the hidden state ``model.hidden_states[k]``, e.g. from
        a continuous emission density. ``-inf`` rules a state out at that
        time; a row of zeros leaves the time unobserved. The model's own
        emission probabilities are not used, so a model with a single
        observable state is enough.
    time_horizon : int, optional
        Number of time steps to infer over. Defaults to ``len(observed)`` for a
        dense list and is required for a map. It may exceed the number of
        observations -- but an MVR with no ``time_range`` then defaults to
        ``[0, time_horizon - 1]``, so it is enforced over the extended horizon
        rather than merely the observed span. With ``log_emissions``, it is
        the number of rows ``T``.
    dtype : torch.dtype, optional
        Floating dtype for torch tensors. ``float32`` is ample in log space.
    device : str or torch.device, optional
        Torch device. On the CPU, when every MVR is homogeneous and enforced
        over the whole horizon, the search runs in NumPy (in ``float64``,
        whatever ``dtype``) over the reachable augmented states only, which is
        much faster; otherwise it runs in torch over the full product of the
        mediation spaces.
    return_augmented : bool, optional
        If ``True``, also return the decoded augmented path.
    return_score : bool, optional
        If ``True``, also return the log probability of the best path (with
        ``log_emissions``, its log start and transition probabilities plus its
        log-likelihoods).

    Returns
    -------
    hidden_path : list
        Most likely feasible hidden-state path in external labels.
    augmented_path : list[dict], optional
        Returned when ``return_augmented`` is ``True``.
    best_logprob : float, optional
        Returned when ``return_score`` is ``True``.

    Raises
    ------
    InvalidInputError
        If both or neither of ``observed`` and ``log_emissions`` are given, or
        ``log_emissions`` is not a ``(T, K)`` array of numbers below ``+inf``
        with ``T >= 1`` and ``T`` equal to ``time_horizon`` if that is given.
    """
    repn = ConstrainedGraphicalModel.ensure(model, HiddenMarkovModel).representation(
        "mvr"
    )
    if (observed is None) == (log_emissions is None):
        given = "both" if log_emissions is not None else "neither"
        raise InvalidInputError(
            f"Give one of observed and log_emissions; {given} was given."
        )

    if observed is not None:
        table = _observed_log_emissions(repn.matvec, observed, time_horizon)
    else:
        table = _checked_log_emissions(
            log_emissions, len(repn.matvec.hidden_states), time_horizon
        )

    return _table_mvr_viterbi(
        repn,
        table,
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
    """:func:`mvr_viterbi` of ``observed`` on an ``"mvr"`` representation."""
    return _table_mvr_viterbi(
        repn,
        _observed_log_emissions(repn.matvec, observed, time_horizon),
        dtype=dtype,
        device=device,
        return_augmented=return_augmented,
        return_score=return_score,
    )


def _observed_log_emissions(
    matvec: MatVecHMMRepresentation,
    observed: list[Any] | dict[int, Any],
    time_horizon: int | None,
) -> np.ndarray:
    """The ``(T, K)`` float64 log emission table of ``observed``."""
    _, log_emit_weights, _ = _resolve_emit_weights(
        matvec,
        torch.as_tensor(np.array(matvec.log_emission_mat), dtype=torch.float64),
        observed,
        time_horizon,
        log=True,
    )
    return log_emit_weights.numpy()


def _checked_log_emissions(
    log_emissions: ArrayLike, num_hidden: int, time_horizon: int | None
) -> np.ndarray:
    """``log_emissions`` as a float64 array, checked as :func:`mvr_viterbi` documents."""
    try:
        table = np.array(log_emissions, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise InvalidInputError(
            f"log_emissions must be an array of numbers: {exc}"
        ) from None

    if table.ndim != 2 or table.shape[0] == 0 or table.shape[1] != num_hidden:
        raise InvalidInputError(
            f"log_emissions must have shape (T, {num_hidden}) with T >= 1 "
            f"(one column per hidden state), got {table.shape}."
        )
    if time_horizon is not None and time_horizon != table.shape[0]:
        raise InvalidInputError(
            f"time_horizon={time_horizon} differs from the {table.shape[0]} "
            "rows of log_emissions."
        )
    if np.isnan(table).any() or (table == np.inf).any():
        raise InvalidInputError("log_emissions must not contain NaN or +inf.")

    return table


def _table_mvr_viterbi(
    repn: MVRHMMRepresentation,
    log_emissions: np.ndarray,
    *,
    dtype: Any,
    device: Any,
    return_augmented: bool,
    return_score: bool,
) -> list[Any] | tuple[Any, ...]:
    """:func:`mvr_viterbi` with the ``(T, K)`` log emission table resolved."""
    matvec, constraints = repn.matvec, list(repn.mvrs)

    if _runs_on_reachable_lattice(matvec, constraints, len(log_emissions), device):
        hidden_index, augmented_path, log_score = _reachable_mvr_viterbi(
            matvec,
            cast(list[HomMVR], constraints),
            log_emissions,
            return_augmented,
        )
    else:
        hidden_index, augmented_path, log_score = _lattice_mvr_viterbi(
            matvec,
            constraints,
            log_emissions,
            dtype=dtype,
            device=device,
            return_augmented=return_augmented,
        )

    hidden_path = [matvec.hidden_states[h] for h in hidden_index]

    if return_augmented:
        if return_score:
            return hidden_path, augmented_path, log_score

        return hidden_path, augmented_path

    if return_score:
        return hidden_path, log_score

    return hidden_path


def _runs_on_reachable_lattice(
    matvec: MatVecHMMRepresentation,
    constraints: list[BaseMVR],
    T: int,
    device: Any,
) -> bool:
    """Whether :func:`_reachable_mvr_viterbi` applies (see ``device`` above)."""
    if torch.device(device).type != "cpu":
        return False

    return all(
        isinstance(mvr, HomMVR) and _validate_time_range(mvr, T) == (0, T - 1)
        for mvr in constraints
    ) and fits_reachable_lattice(constraints, len(matvec.hidden_states))


def _reachable_mvr_viterbi(
    matvec: MatVecHMMRepresentation,
    constraints: list[HomMVR],
    log_emissions: np.ndarray,
    return_augmented: bool,
) -> tuple[list[int], list[dict[str, Any]] | None, float]:
    """Viterbi over the reachable augmented states of homogeneous MVRs, in NumPy."""
    lattice = reachable_lattice(constraints, len(matvec.hidden_states))
    path, log_score = reachable_viterbi(
        lattice,
        np.array(matvec.log_start_vec),
        np.array(matvec.log_transition_mat),
        log_emissions,
    )
    rows = lattice.states[path].tolist()

    augmented_path = None
    if return_augmented:
        # Every MVR is active at every time, in the format of
        # _decode_dynamic_augmented_path.
        augmented_path = [
            {
                "time": t,
                "hidden_index": row[0],
                "mvr_indices": dict(enumerate(row[1:])),
                "mvr_states": {
                    i: mvr.mediation_states[m]
                    for i, (mvr, m) in enumerate(zip(constraints, row[1:]))
                },
            }
            for t, row in enumerate(rows)
        ]

    return [row[0] for row in rows], augmented_path, log_score


def _lattice_mvr_viterbi(
    matvec: MatVecHMMRepresentation,
    constraints: list[BaseMVR],
    log_emissions: np.ndarray,
    *,
    dtype: Any,
    device: Any,
    return_augmented: bool,
) -> tuple[list[int], list[dict[str, Any]] | None, float]:
    """Viterbi in torch over the full product of the mediation spaces."""
    log_start_vec, log_transition_mat, _ = _hmm_to_torch(
        matvec,
        log=True,
        dtype=dtype,
        device=device,
    )
    log_emit_weights = torch.as_tensor(log_emissions, dtype=dtype, device=device)
    T = len(log_emissions)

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

    hidden_index = [aug_idx[0] for aug_idx in augmented_index_path]

    augmented_path = None
    if return_augmented:
        augmented_path = _decode_dynamic_augmented_path(
            augmented_index_path,
            active_by_time,
            mvr_infos,
        )

    return hidden_index, augmented_path, log_score

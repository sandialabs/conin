import math
import time
from dataclasses import dataclass
from typing import Any, ClassVar, cast

import numpy as np
import torch

from conin.constraints.mvr import BaseMVR, HomMVR
from conin.exceptions import InfeasibleQueryError
from conin.representations.matvec import MatVecHMMRepresentation
from conin.representations.mvr import MVRHMMRepresentation

from conin.algorithms.results import TerminationCondition
from conin.algorithms.full_map.results import (
    MapSolution,
    RawMapResults,
    RawSolution,
)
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
    _resolve_horizon,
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


@dataclass(frozen=True, kw_only=True)
class MvrViterbiSolution(MapSolution):
    """A solution of ``fmap_query(method="mvr_viterbi")``.

    A :class:`~conin.algorithms.full_map.results.MapSolution` with
    ``augmented``: the decoded augmented path (a read-only list), or
    ``None`` if it was not asked for (``return_augmented=False``).
    """

    FROZEN_FIELDS: ClassVar[tuple[str, ...]] = ("states", "augmented")

    augmented: list[Any] | None = None


def _mvr_viterbi(
    repn: MVRHMMRepresentation,
    observed: list[Any] | dict[int, Any],
    *,
    time_horizon: int | None = None,
    dtype: Any = torch.float32,
    device: Any = "cpu",
    return_augmented: bool = True,
) -> RawMapResults:
    """``fmap_query(method="mvr_viterbi")`` on an ``"mvr"`` representation, before scoring.

    The solution's ``log_potential`` is the search's own score (in
    ``dtype``); ``fmap_query`` rescores it on the
    model.
    """
    matvec, constraints = repn.matvec, list(repn.mvrs)
    start = time.perf_counter()
    try:
        if _runs_on_reachable_lattice(
            matvec, constraints, observed, time_horizon, device
        ):
            hidden_index, augmented_path, log_score = _reachable_mvr_viterbi(
                matvec,
                cast(list[HomMVR], constraints),
                observed,
                time_horizon,
                return_augmented,
            )
        else:
            hidden_index, augmented_path, log_score = _lattice_mvr_viterbi(
                matvec,
                constraints,
                observed,
                time_horizon=time_horizon,
                dtype=dtype,
                device=device,
                return_augmented=return_augmented,
            )
    except InfeasibleQueryError as e:
        return RawMapResults.none(
            time.perf_counter() - start,
            TerminationCondition.infeasible_or_zero_probability,
            f"{e} (the constraints exclude every path, or the allowed ones "
            "have probability zero)",
            solution_class=MvrViterbiSolution,
        )
    solve_time = time.perf_counter() - start

    return RawMapResults(
        solutions=[
            RawSolution(
                states=[matvec.hidden_states[h] for h in hidden_index],
                log_potential=float(log_score),
                fields=dict(augmented=augmented_path),
            )
        ],
        solve_time=solve_time,
        solution_class=MvrViterbiSolution,
    )


def _runs_on_reachable_lattice(
    matvec: MatVecHMMRepresentation,
    constraints: list[BaseMVR],
    observed: list[Any] | dict[int, Any],
    time_horizon: int | None,
    device: Any,
) -> bool:
    """Whether :func:`_reachable_mvr_viterbi` applies (see ``device`` above)."""
    if torch.device(device).type != "cpu":
        return False

    T, _ = _resolve_horizon(observed, time_horizon)

    return all(
        isinstance(mvr, HomMVR) and _validate_time_range(mvr, T) == (0, T - 1)
        for mvr in constraints
    ) and fits_reachable_lattice(constraints, len(matvec.hidden_states))


def _reachable_mvr_viterbi(
    matvec: MatVecHMMRepresentation,
    constraints: list[HomMVR],
    observed: list[Any] | dict[int, Any],
    time_horizon: int | None,
    return_augmented: bool,
) -> tuple[list[int], list[dict[str, Any]] | None, float]:
    """Viterbi over the reachable augmented states of homogeneous MVRs, in NumPy."""
    log_start_vec, log_transition_mat, log_emission_mat = _hmm_to_torch(
        matvec, log=True, dtype=torch.float64
    )
    _, log_emit_weights, _ = _resolve_emit_weights(
        matvec, log_emission_mat, observed, time_horizon, log=True
    )

    lattice = reachable_lattice(constraints, len(matvec.hidden_states))
    path, log_score = reachable_viterbi(
        lattice,
        log_start_vec.numpy(),
        log_transition_mat.numpy(),
        log_emit_weights.numpy(),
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
    observed: list[Any] | dict[int, Any],
    *,
    time_horizon: int | None,
    dtype: Any,
    device: Any,
    return_augmented: bool,
) -> tuple[list[int], list[dict[str, Any]] | None, float]:
    """Viterbi in torch over the full product of the mediation spaces."""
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

    hidden_index = [aug_idx[0] for aug_idx in augmented_index_path]

    augmented_path = None
    if return_augmented:
        augmented_path = _decode_dynamic_augmented_path(
            augmented_index_path,
            active_by_time,
            mvr_infos,
        )

    return hidden_index, augmented_path, log_score

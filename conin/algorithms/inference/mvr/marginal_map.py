import math
import time
import warnings
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any, ClassVar

import numpy as np
import torch

from conin.constrained_models import ConstrainedGraphicalModel
from conin.exceptions import InfeasibleQueryError, InvalidInputError
from conin.graphical_models import HiddenMarkovModel

from conin.algorithms.results import TerminationCondition
from conin.algorithms.inference.results import (
    MapQueryResults,
    MapSolution,
    RawMapResults,
    RawSolution,
    finish,
)
from conin.algorithms.util.mvr_kernels import (
    ACCUM_DTYPE,
    NEG_INF,
    _build_sumprod_ctx,
    _decode_dynamic_augmented_path,
    _initial_sumprod_message,
    _maxplus_step,
    _model_parts,
    _resolve_horizon,
    _sum_step,
    _sum_step_backward,
)

# ======================================================================
# Helpers
# ======================================================================


def _forward_prefix(ctx: dict[str, Any], first_query: int) -> Any:
    """Sum forward from ``t = 0``, giving the weight of every augmented state there."""
    log_P = _initial_sumprod_message(ctx)

    for t in range(1, first_query + 1):
        log_P = _sum_step(ctx, log_P, t)

    return log_P[0]


def _is_allocation_failure(exc: BaseException) -> bool:
    """Whether an exception is torch failing to allocate rather than a real bug."""
    if isinstance(exc, MemoryError):
        return True

    if isinstance(exc, getattr(torch.cuda, "OutOfMemoryError", ())):
        return True

    text = str(exc).lower()

    return any(
        marker in text
        for marker in ("out of memory", "can't allocate", "cannot allocate", "alloc")
    )


def _gap_is_bare(ctx: dict[str, Any], s: int, s_next: int) -> bool:
    """Whether ``(s, s_next]`` carries no mediation axis and no interior observation."""
    if any(ctx["active_by_time"][t] for t in range(s, s_next + 1)):
        return False

    return not any(t in ctx["observed_index"] for t in range(s + 1, s_next))


def _gap_operator(ctx: dict[str, Any], s: int, s_next: int) -> Any:
    """Sum out the interior of ``(s, s_next]`` into a transfer operator between its ends."""
    K = ctx["K"]
    src_total = K * math.prod(ctx["dims_by_time"][s])
    dst_total = K * math.prod(ctx["dims_by_time"][s_next])

    if _gap_is_bare(ctx, s, s_next):
        # A stochastic matrix stays stochastic under powering, so this cannot underflow.
        operator = torch.linalg.matrix_power(ctx["transition_mat"], s_next - s)

        return operator.log() + ctx["log_emit_weights"][s_next].reshape(1, K)

    try:
        log_P = torch.full(
            (src_total, src_total),
            NEG_INF,
            dtype=ctx["dtype"],
            device=ctx["device"],
        )
        log_P.fill_diagonal_(0.0)
        log_P = log_P.reshape(src_total, K, -1)

        for t in range(s + 1, s_next + 1):
            log_P = _sum_step(ctx, log_P, t)
    except (RuntimeError, MemoryError) as exc:
        if not _is_allocation_failure(exc):
            raise

        # Torch reports the byte count but not the cause, which is always an MVR
        # window covering times that are being summed out.
        spanning = sorted(
            set(ctx["active_by_time"][s]) & set(ctx["active_by_time"][s_next])
        )
        raise InvalidInputError(
            f"Summing out the interior of ({s}, {s_next}] needs a "
            f"{src_total} x {dst_total} transfer operator "
            f"({src_total * dst_total} entries). MVRs {spanning} span this gap. "
            f"Align their time_range to a query time so the gap carries no "
            f"mediation axis."
        ) from exc

    return log_P.reshape(src_total, dst_total)


def _backward_suffix(ctx: dict[str, Any], last_query: int) -> Any:
    """Sum backward from the end of the horizon down to the last query time."""
    K = ctx["K"]
    T = ctx["T"]

    # log 1 -- the empty future contributes nothing.
    log_beta = torch.zeros(
        (K, math.prod(ctx["dims_by_time"][T - 1])),
        dtype=ctx["dtype"],
        device=ctx["device"],
    )

    for t in range(T - 1, last_query, -1):
        log_beta, _ = _sum_step_backward(ctx, log_beta, t)

    return log_beta


# ======================================================================
# Query times
# ======================================================================


def _resolve_query_times(query_times: Iterable[int] | None, T: int) -> list[int]:
    """Normalize the query set to a sorted list of distinct times inside the horizon."""
    if query_times is None:
        return list(range(T))

    times = list(query_times)

    for t in times:
        if not isinstance(t, (int, np.integer)):
            raise InvalidInputError(f"Query time must be an integer: {t!r}")
        if not 0 <= t < T:
            raise InvalidInputError(f"Query time {t} is outside the horizon [0, {T}).")

    times = sorted({int(t) for t in times})

    if not times:
        raise InvalidInputError("query_times must name at least one time.")

    return times


# ======================================================================
# Marginal MAP
# ======================================================================


@dataclass(frozen=True, kw_only=True)
class MvrMarginalMapSolution(MapSolution):
    """The solution of :func:`mvr_marginal_map`.

    A :class:`~conin.algorithms.inference.results.MapSolution` whose
    ``states`` is ``{query time: hidden state}`` and whose ``log_potential``
    is the log of the maximized marginal, ``log P(h_Q, observed)`` (the
    other times summed out).  ``augmented`` is the decoded augmented path at
    the query times (a read-only list; each entry carries its ``time``), or
    ``None`` if it was not asked for.
    """

    FROZEN_FIELDS: ClassVar[tuple[str, ...]] = ("states", "augmented")

    augmented: list[Any] | None = None


# TODO: the only public inference function besides map_query. It is to move
# behind a query function of its own (as map_query is for MAP), when the
# learning and sampling tasks get theirs; keep it public until then.
def mvr_marginal_map(
    model: HiddenMarkovModel | ConstrainedGraphicalModel,
    observed: list[Any] | dict[int, Any],
    *,
    time_horizon: int | None = None,
    query_times: Iterable[int] | None = None,
    dtype: Any = torch.float32,
    device: Any = "cpu",
    return_augmented: bool = True,
) -> MapQueryResults:
    """Marginal-MAP decoding of an MVR-augmented constrained HMM at chosen times.

    Marginal-MAP inference over the augmented chain for a subset of times. The
    augmented chain is itself an HMM, and this is plain marginal MAP over it: the
    augmented state (hidden x mediation) is maximized at a user-defined list of
    times and every other time-step is marginalized out. Then, projects just the
    hidden part to return the marginal-MAP path in the original hidden space. Since
    m_t is a deterministic function of h_{1:t}, this still returns the correct
    marginal-MAP path.

    NOTE: Marginalized times can still have emissions.

    Parameters
    ----------
    model : HiddenMarkovModel or ConstrainedGraphicalModel (of an HMM)
        Hidden Markov model with ``"mvr"`` constraints (a bare HMM has none).
        The MVRs come from its ``"mvr"`` representation.
    observed : list or dict
        Observed sequence in external observed-state labels, either a dense
        list timed by position or a sparse ``{time: label}`` map.
    time_horizon : int, optional
        Number of time steps to infer over. Defaults to ``len(observed)`` for a
        dense list and is required for a map.
    query_times : sequence of int, optional
        Times to maximize over. Defaults to every time, which reproduces
        Viterbi exactly and warns, since the dedicated implementation is
        cheaper.
    dtype : torch.dtype, optional
        Floating dtype for torch tensors.
    device : str or torch.device, optional
        Torch device.
    return_augmented : bool, optional
        If ``True``, decode the augmented path into the solution's
        ``augmented``; otherwise it is ``None``.

    Returns
    -------
    MapQueryResults
        One :class:`MvrMarginalMapSolution`: ``states`` maps each query time
        (in time order) to its hidden state in external labels, and
        ``log_potential`` is the log of the maximized marginal.  If no path
        satisfies the MVRs with positive probability, there is no solution
        and ``termination_condition`` is ``"infeasible_or_zero_probability"``;
        ``termination_message`` says where the search found it.
    """
    T, _ = _resolve_horizon(observed, time_horizon)
    times = _resolve_query_times(query_times, T)
    if len(times) == T:
        warnings.warn(
            "query_times covers the whole horizon, so this reduces to Viterbi. "
            "mvr_viterbi computes the same result more cheaply.",
            UserWarning,
            stacklevel=2,
        )
    start = time.perf_counter()
    try:
        states, augmented, log_score = _marginal_map_search(
            model,
            observed,
            time_horizon=time_horizon,
            times=times,
            dtype=dtype,
            device=device,
            return_augmented=return_augmented,
        )
    except InfeasibleQueryError as e:
        return finish(
            RawMapResults.none(
                time.perf_counter() - start,
                TerminationCondition.infeasible_or_zero_probability,
                f"{e} (the constraints exclude every path, or the allowed ones "
                "have probability zero)",
                solution_class=MvrMarginalMapSolution,
            )
        )
    return finish(
        RawMapResults(
            solutions=[
                RawSolution(
                    states=states,
                    log_potential=log_score,
                    fields=dict(augmented=augmented),
                )
            ],
            solve_time=time.perf_counter() - start,
            solution_class=MvrMarginalMapSolution,
        )
    )


def _marginal_map_search(
    model: HiddenMarkovModel | ConstrainedGraphicalModel,
    observed: list[Any] | dict[int, Any],
    *,
    time_horizon: int | None,
    times: list[int],
    dtype: Any,
    device: Any,
    return_augmented: bool,
) -> tuple[dict[int, Any], list[dict[str, Any]] | None, float]:
    """The marginal-MAP search of :func:`mvr_marginal_map` over ``times``.

    Returns ``({time: hidden state}, augmented path or None, log score)``;
    raises ``InfeasibleQueryError`` if no feasible path exists.
    """
    hmm, constraints = _model_parts(model)
    ctx = _build_sumprod_ctx(
        hmm,
        constraints,
        observed,
        time_horizon=time_horizon,
        dtype=dtype,
        device=device,
    )

    matvec = ctx["matvec"]
    K = ctx["K"]
    mvr_infos = ctx["mvr_infos"]
    active_by_time = ctx["active_by_time"]
    dims_by_time = ctx["dims_by_time"]
    shapes = ctx["shapes"]
    log_emit_weights = ctx["log_emit_weights"]
    log_transition_t = ctx["log_transition_t"]

    def check_feasible(V: Any, where: str) -> None:
        if not torch.isfinite(V.max()):
            raise InfeasibleQueryError(f"No feasible augmented path {where}.")

    # Sum out everything before the first query time.
    V = _forward_prefix(ctx, times[0]).reshape(shapes[times[0]])
    check_feasible(V, f"at time {times[0]}")

    # Wider than the tensors it sums: with one query time per step this accumulates T times.
    log_score = torch.zeros((), dtype=ACCUM_DTYPE, device=device)

    # Max-plus recursion over the coarse chain of query times.
    backptr: list[Any] = []

    for prev_time, curr_time in zip(times, times[1:]):
        if curr_time == prev_time + 1:
            # Adjacent: no interior to sum out, so take the ordinary scatter
            # step and never materialize an operator.
            V, step_backptr = _maxplus_step(
                V,
                curr_time,
                K=K,
                mvr_infos=mvr_infos,
                prev_active=active_by_time[prev_time],
                curr_active=active_by_time[curr_time],
                prev_dims=dims_by_time[prev_time],
                curr_dims=dims_by_time[curr_time],
                log_transition_t=log_transition_t,
                log_emit_t=log_emit_weights[curr_time],
                dtype=dtype,
                device=device,
            )
        else:
            # Fold V into the operator in place: it is the largest tensor here,
            # so an extra copy of it is worth avoiding.
            candidate = _gap_operator(ctx, prev_time, curr_time)
            candidate += V.reshape(-1, 1)

            best, step_backptr = candidate.max(dim=0)

            V = best.reshape(shapes[curr_time])
            step_backptr = step_backptr.reshape(shapes[curr_time])

        backptr.append(step_backptr)

        scale = V.max()
        check_feasible(V, f"at time {curr_time}")

        log_score = log_score + scale
        V = V - scale

    # Sum out everything after the last query time.
    V = V + _backward_suffix(ctx, times[-1]).reshape(shapes[times[-1]])
    check_feasible(V, "at the final query time")

    log_score = float(log_score + V.max())

    # Backtracking over the coarse chain.
    final_flat = int(torch.argmax(V).item())
    curr_idx = tuple(int(x) for x in np.unravel_index(final_flat, shapes[times[-1]]))

    augmented_index_path = [curr_idx]

    for position in range(len(times) - 1, 0, -1):
        prev_flat = int(backptr[position - 1][curr_idx].item())
        curr_idx = tuple(
            int(x) for x in np.unravel_index(prev_flat, shapes[times[position - 1]])
        )
        augmented_index_path.append(curr_idx)

    augmented_index_path.reverse()

    states = {
        t: matvec.hidden_states[aug_idx[0]]
        for t, aug_idx in zip(times, augmented_index_path)
    }
    augmented_path = None
    if return_augmented:
        augmented_path = _decode_dynamic_augmented_path(
            augmented_index_path,
            active_by_time,
            mvr_infos,
            times=times,
        )
    return states, augmented_path, log_score

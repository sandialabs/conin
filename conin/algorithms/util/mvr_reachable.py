"""Max-product over the reachable augmented states of homogeneous MVRs, in NumPy.

When every MVR is homogeneous and enforced over the whole horizon, the
augmented chain over ``(hidden state, mediation state of each MVR)`` is the
same at every time step, so it is compiled once (:func:`reachable_lattice`):
only the augmented states reachable from a start state, and from which every
MVR can still accept, are kept, with the edges between them. A Viterbi step
(:func:`reachable_viterbi`) is then a few NumPy calls over those edges, where
the torch kernel (``mvr_kernels``) works over the full product of the
mediation spaces with a few dozen tensor calls per step.
"""

import dataclasses
import math
from collections.abc import Sequence

import numpy as np
from numpy.typing import NDArray

from conin.constraints.mvr import BaseMVR, HomMVR
from conin.exceptions import InfeasibleQueryError

IntArray = NDArray[np.intp]
FloatArray = NDArray[np.float64]

# Augmented states are keyed by their flat index in the full product space,
# which must fit in an int64.
_MAX_FLAT_SIZE = 2**62


@dataclasses.dataclass(frozen=True)
class ReachableLattice:
    """The reachable, co-reachable augmented states of homogeneous MVRs.

    ``states[i]`` is ``(hidden index, mediation index of each MVR)``, and the
    states are sorted by their C-order flat index in the full product space,
    as the torch kernel orders them. The edges ``src[e] -> dst[e]`` are sorted
    by destination; ``seg_starts`` and ``seg_dst`` give the first edge and the
    destination of each run of edges into one state.
    """

    states: IntArray
    initial: IntArray
    accepting: NDArray[np.bool_]
    src: IntArray
    dst: IntArray
    seg_starts: IntArray
    seg_dst: IntArray


def fits_reachable_lattice(mvrs: Sequence[BaseMVR], num_hidden: int) -> bool:
    """Whether the full product space of ``mvrs`` is small enough to key."""
    size = num_hidden * math.prod(mvr.repn.num_mediation_states for mvr in mvrs)
    return size < _MAX_FLAT_SIZE


def _live_states(next_idx: IntArray, accepts: NDArray[np.bool_]) -> NDArray[np.bool_]:
    """The mediation states of one MVR from which it can still accept."""
    live = accepts.copy()

    while True:
        # next_idx[h_curr, m_prev] is m_curr.
        grown = live | live[next_idx].any(axis=0)
        if np.array_equal(grown, live):
            return live
        live = grown


def _ranges(starts: IntArray, counts: IntArray) -> IntArray:
    """Concatenate ``range(start, start + count)`` for each pair."""
    offsets = np.cumsum(counts) - counts
    return np.arange(counts.sum()) - np.repeat(offsets - starts, counts)


def reachable_lattice(mvrs: Sequence[HomMVR], num_hidden: int) -> ReachableLattice:
    """Compile the augmented chain of ``mvrs`` (aligned to the HMM) once.

    Call :func:`fits_reachable_lattice` first.
    """
    K = num_hidden
    ini_idx = [np.asarray(mvr.repn.ini_idx, dtype=np.intp) for mvr in mvrs]
    next_idx = [np.asarray(mvr.repn.next_idx, dtype=np.intp) for mvr in mvrs]
    accepts = [np.asarray(mvr.repn.evl_array) > 0 for mvr in mvrs]
    live = [_live_states(nxt, acc) for nxt, acc in zip(next_idx, accepts)]

    dims = [K] + [mvr.repn.num_mediation_states for mvr in mvrs]
    strides = np.array(
        [math.prod(dims[i + 1 :]) for i in range(len(dims))], dtype=np.int64
    )

    def all_live(rows: IntArray) -> NDArray[np.bool_]:
        ok = np.ones(len(rows), dtype=bool)
        for i, live_i in enumerate(live):
            ok &= live_i[rows[:, 1 + i]]
        return ok

    # Forward search from the start states, level by level.
    start = np.column_stack([np.arange(K)] + ini_idx).astype(np.intp)
    start = start[all_live(start)]

    known = start @ strides
    frontier = start
    edge_src: list[NDArray[np.int64]] = []
    edge_dst: list[NDArray[np.int64]] = []

    while len(frontier):
        rows = np.repeat(frontier, K, axis=0)
        h_curr = np.tile(np.arange(K), len(frontier))
        succ = np.column_stack(
            [h_curr] + [nxt[h_curr, rows[:, 1 + i]] for i, nxt in enumerate(next_idx)]
        ).astype(np.intp)

        keep = all_live(succ)
        succ = succ[keep]
        succ_keys = succ @ strides
        edge_src.append(rows[keep] @ strides)
        edge_dst.append(succ_keys)

        new_keys, first = np.unique(succ_keys, return_index=True)
        is_new = ~np.isin(new_keys, known)
        frontier = succ[first[is_new]]
        known = np.concatenate([known, new_keys[is_new]])

    keys = np.sort(known)
    src = np.searchsorted(keys, np.concatenate(edge_src)) if edge_src else keys[:0]
    dst = np.searchsorted(keys, np.concatenate(edge_dst)) if edge_dst else keys[:0]
    states = np.stack(np.unravel_index(keys, dims), axis=1).astype(np.intp)

    accepting = np.ones(len(keys), dtype=bool)
    for i, acc in enumerate(accepts):
        accepting &= acc[states[:, 1 + i]]

    # Drop the states from which the MVRs cannot all accept together: walk the
    # edges backward from the accepting states, visiting each edge once.
    by_dst = np.argsort(dst, kind="stable")
    in_starts = np.searchsorted(dst[by_dst], np.arange(len(keys)))
    in_counts = np.bincount(dst, minlength=len(keys))

    alive = accepting.copy()
    frontier_idx = np.flatnonzero(accepting)
    while len(frontier_idx):
        preds = src[by_dst[_ranges(in_starts[frontier_idx], in_counts[frontier_idx])]]
        preds = np.unique(preds[~alive[preds]])
        alive[preds] = True
        frontier_idx = preds

    renumber = np.cumsum(alive) - 1
    kept = alive[src] & alive[dst]
    src, dst = renumber[src[kept]], renumber[dst[kept]]
    edge_keys = keys[alive][src]

    # Break ties toward the smallest predecessor mediation index, then the
    # smallest predecessor hidden state, as mvr_kernels._maxplus_step does.
    num_mediation = int(strides[0])
    tie = (edge_keys % num_mediation) * K + edge_keys // num_mediation
    order = np.lexsort((tie, dst))
    src, dst = src[order], dst[order]

    seg_dst, seg_starts = np.unique(dst, return_index=True)
    start_pos = np.searchsorted(keys, start @ strides)

    return ReachableLattice(
        states=states[alive],
        initial=renumber[start_pos[alive[start_pos]]],
        accepting=accepting[alive],
        src=src.astype(np.intp),
        dst=dst.astype(np.intp),
        seg_starts=seg_starts.astype(np.intp),
        seg_dst=seg_dst.astype(np.intp),
    )


def reachable_viterbi(
    lattice: ReachableLattice,
    log_start_vec: FloatArray,
    log_transition_mat: FloatArray,
    log_emit_weights: FloatArray,
) -> tuple[IntArray, float]:
    """Best accepting path through ``lattice``, as state indices, and its score.

    ``log_emit_weights`` is the ``(T, K)`` table of
    ``mvr_kernels._resolve_emit_weights``. Raises ``InfeasibleQueryError``,
    naming the time at which the lattice died, if no path accepts.
    """
    T = log_emit_weights.shape[0]
    hidden = lattice.states[:, 0]
    src, seg_starts, seg_dst = lattice.src, lattice.seg_starts, lattice.seg_dst
    n = len(hidden)

    trans = log_transition_mat[hidden[src], hidden[lattice.dst]]
    seg_of_edge = np.repeat(
        np.arange(len(seg_starts)), np.diff(np.append(seg_starts, len(src)))
    )
    edge_ids = np.arange(len(src))
    seg_hidden = hidden[seg_dst]

    V = np.full(n, -np.inf)
    initial = lattice.initial
    V[initial] = log_start_vec[hidden[initial]] + log_emit_weights[0, hidden[initial]]

    if not np.isfinite(V).any():
        raise InfeasibleQueryError("No feasible augmented path at time 0.")

    if T > 1 and not len(src):
        raise InfeasibleQueryError("No feasible augmented path at time 1.")

    backptr = np.zeros((T, n), dtype=np.intp)

    for t in range(1, T):
        candidate = V[src] + trans
        best = np.maximum.reduceat(candidate, seg_starts)
        # The first edge of each run attaining its maximum.
        winner = np.minimum.reduceat(
            np.where(candidate == best[seg_of_edge], edge_ids, len(src)), seg_starts
        )

        # candidate holds what is needed of V, so V is overwritten in place.
        V.fill(-np.inf)
        V[seg_dst] = best + log_emit_weights[t, seg_hidden]
        backptr[t, seg_dst] = src[winner]

        if not np.isfinite(V).any():
            raise InfeasibleQueryError(f"No feasible augmented path at time {t}.")

    final = np.where(lattice.accepting, V, -np.inf)
    end = int(np.argmax(final))

    if not np.isfinite(final[end]):
        raise InfeasibleQueryError(f"No feasible augmented path at time {T - 1}.")

    path = np.empty(T, dtype=np.intp)
    path[T - 1] = end
    for t in range(T - 1, 0, -1):
        path[t - 1] = backptr[t, path[t]]

    return path, float(final[end])

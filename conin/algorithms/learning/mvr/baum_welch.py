"""
Baum-Welch / EM for an MVR-constrained hidden Markov model.

NOTE: The generative model is the unconstrained HMM! Feasibility is an observed
fact about each realized hidden path. The complete-data likelihood is therefore
``P(x, y | theta) * 1[x feasible]`` Hence, maximizing ``E_q[log P(x, y | theta)]``
is the ordinary exact, closed-form, monotone EM on log P(y, constraints | theta)
"""

import math
import time
import warnings
from collections.abc import Iterable, Sequence
from typing import Any, Literal, cast, overload

import numpy as np
import torch
from numpy.typing import NDArray

from conin.constrained_models import ConstrainedGraphicalModel
from conin.exceptions import InvalidInputError

from conin.graphical_models import HiddenMarkovModel
from conin.algorithms.learning.results import LearningResults, em_termination
from conin.algorithms.util.mvr_kernels import (
    ACCUM_DTYPE,
    Device,
    _build_static_context,
    _build_sumprod_ctx,
    _dest_at,
    _forward_messages,
    _model_parts,
    _resolve_horizon,
    _sum_step_backward,
)

# ======================================================================
# Forward-backward
# ======================================================================


def _normalized_exp(log_values: torch.Tensor) -> torch.Tensor:
    """Exponentiate log-weights, normalized to sum to ``1``."""
    total = torch.logsumexp(log_values.reshape(-1), dim=0)

    return (log_values - total).exp()


def _transition_posterior(
    ctx: dict[str, Any],
    log_alpha_prev: torch.Tensor,
    log_beta_tilde: torch.Tensor,
    t: int,
) -> torch.Tensor:
    """Posterior over ``(h_prev, h_curr)`` across ``t-1 -> t``, mediation summed out."""
    K = ctx["K"]

    # log_beta_tilde is [h_curr, m_curr]; dest is [h_curr, m_prev] -> m_curr.
    gathered = log_beta_tilde.gather(1, _dest_at(ctx, t))

    # (h_prev, h_curr, m_prev), contracted down to (h_prev, h_curr).
    joint = log_alpha_prev.unsqueeze(1) + gathered.unsqueeze(0)
    log_xi = torch.logsumexp(joint, dim=2)

    log_xi = log_xi + ctx["log_transition_mat"]
    log_xi = log_xi + ctx["log_emit_weights"][t].reshape(1, K)

    return _normalized_exp(log_xi)


def _forward_backward(
    ctx: dict[str, Any], *, want_xi: bool = False, want_augmented: bool = False
) -> "tuple[torch.Tensor, torch.Tensor, float, torch.Tensor | None, list[torch.Tensor] | None]":
    """Constrained forward-backward; returns gamma, counts, loglik, xi, gamma_aug."""
    K, T = ctx["K"], ctx["T"]
    dtype, device = ctx["dtype"], ctx["device"]

    log_alpha, log_norm = _forward_messages(ctx)

    loglik = float(log_norm + torch.logsumexp(log_alpha[-1].reshape(-1), dim=0))

    gamma = torch.zeros((T, K), dtype=ACCUM_DTYPE, device=device)
    trans_counts = torch.zeros((K, K), dtype=ACCUM_DTYPE, device=device)

    gamma_augmented: list[Any] | None = [None] * T if want_augmented else None
    xi_reversed: list[torch.Tensor] | None = [] if want_xi else None

    def record(t: int, log_beta: torch.Tensor) -> None:
        # gamma[t] normalizes to 1, so the alpha/beta rescalings cancel and go untracked.
        posterior = _normalized_exp(log_alpha[t] + log_beta)

        gamma[t] = posterior.sum(dim=1).to(ACCUM_DTYPE)

        if gamma_augmented is not None:
            gamma_augmented[t] = posterior.reshape(ctx["shapes"][t])

    # log 1 -- the empty future contributes nothing.
    log_beta = torch.zeros(
        (K, math.prod(ctx["dims_by_time"][T - 1])),
        dtype=dtype,
        device=device,
    )
    record(T - 1, log_beta)

    for t in range(T - 1, 0, -1):
        log_beta_prev, log_beta_tilde = _sum_step_backward(ctx, log_beta, t)

        xi_t = _transition_posterior(ctx, log_alpha[t - 1], log_beta_tilde, t)
        trans_counts += xi_t.to(ACCUM_DTYPE)

        if xi_reversed is not None:
            xi_reversed.append(xi_t)

        # Not an error here, unlike the forward pass: a state may have no feasible future.
        shift = log_beta_prev.max()
        log_beta = log_beta_prev - shift if torch.isfinite(shift) else log_beta_prev

        record(t - 1, log_beta)

    xi = None

    if xi_reversed is not None:
        xi_reversed.reverse()
        xi = (
            torch.stack(xi_reversed)
            if xi_reversed
            else torch.zeros((0, K, K), dtype=dtype, device=device)
        )

    return gamma, trans_counts, loglik, xi, gamma_augmented


# ======================================================================
# E step
# ======================================================================


def _e_step_counts(
    ctx: dict[str, Any],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, float]:
    """Expected ``(init_counts, trans_counts, emit_counts, loglik)`` for one sequence."""
    K = ctx["K"]
    device = ctx["device"]

    gamma, trans_counts, loglik, _, _ = _forward_backward(ctx)

    # Only observed times carry an emission statistic; the rest still drive the chain.
    num_observed = ctx["hmm"].num_observable_states
    emit_counts = torch.zeros((K, num_observed), dtype=ACCUM_DTYPE, device=device)

    if ctx["observed_index"]:
        times, observed = zip(*ctx["observed_index"].items())
        times = torch.as_tensor(times, dtype=torch.long, device=device)
        observed = torch.as_tensor(observed, dtype=torch.long, device=device)
        emit_counts.index_add_(1, observed, gamma[times].T)

    return gamma[0], trans_counts, emit_counts, loglik


# ======================================================================
# M step
# ======================================================================


def _parameters(
    hmm: HiddenMarkovModel,
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """``(start, transition, emission)``: the read-only arrays of ``hmm``'s ``"matvec"``."""
    repn = hmm.representation("matvec")
    return repn.start_vec, repn.transition_mat, repn.emission_mat


def _support_masks(hmm: HiddenMarkovModel) -> dict[str, NDArray[np.float64]]:
    """Binary masks of the entries an initial HMM puts positive mass on."""
    masks = {
        name: (array > 0.0).astype(np.float64)
        for name, array in zip(("start", "transition", "emission"), _parameters(hmm))
    }

    zeros = {
        name: int(mask.size - mask.sum())
        for name, mask in masks.items()
        if mask.sum() < mask.size
    }

    if zeros:
        detail = ", ".join(f"{name} ({count})" for name, count in zeros.items())
        warnings.warn(
            f"Initial model has zero-probability entries in {detail}. These "
            f"are treated as structural and stay zero for the whole EM run. "
            f"Pass a model with strictly positive parameters (see "
            f"HiddenMarkovModel.make_non_zero) if they were not intended.",
            UserWarning,
            stacklevel=3,
        )

    return masks


def _normalize_on_support(
    counts: NDArray[np.float64],
    support: NDArray[np.float64],
    eps: float,
    fallback: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Normalize rows over their support; a row with no mass keeps its current value."""
    mat = counts * support

    # Decided before smoothing, or the pseudocount alone would carry the row to uniform.
    empty = mat.sum(axis=1) <= 0

    if eps > 0:
        mat = mat + eps * support

    mat[empty] = fallback[empty]

    return mat / mat.sum(axis=1, keepdims=True)


def _m_step(
    hmm: HiddenMarkovModel,
    counts: Iterable[torch.Tensor],
    masks: dict[str, NDArray[np.float64]],
    pseudocount: float,
    update: Iterable[str],
) -> HiddenMarkovModel:
    """Normalize the expected counts on support and return a new ``hmm``."""
    init_counts, trans_counts, emit_counts = (c.cpu().numpy() for c in counts)

    start, transition, emission = _parameters(hmm)

    if "start" in update:
        start = _normalize_on_support(
            init_counts.reshape(1, -1),
            masks["start"].reshape(1, -1),
            pseudocount,
            start.reshape(1, -1),
        ).reshape(-1)

    if "transition" in update:
        transition = _normalize_on_support(
            trans_counts, masks["transition"], pseudocount, transition
        )

    if "emission" in update:
        emission = _normalize_on_support(
            emit_counts, masks["emission"], pseudocount, emission
        )

    return _rebuild_hmm(hmm, start, transition, emission)


def _rebuild_hmm(
    hmm: HiddenMarkovModel,
    start: Sequence[float] | NDArray[np.float64],
    transition: Sequence[Sequence[float]] | NDArray[np.float64],
    emission: Sequence[Sequence[float]] | NDArray[np.float64],
) -> HiddenMarkovModel:
    """Return a new ``HiddenMarkovModel`` with ``hmm``'s labels and new parameters.

    ``HiddenMarkovModel`` is immutable, so updated parameters require a new
    instance. Arrays are indexed as ``hmm``'s ``"matvec"`` representation.
    """
    # The rebuilt model keeps hmm's state order, and with it the alignment of
    # the MVRs of the "mvr" representation.
    old = hmm.representation("matvec")
    hidden, observed = old.hidden_states, old.observable_states
    return HiddenMarkovModel(
        start_probs={h: float(start[i]) for i, h in enumerate(hidden)},
        transition_probs={
            (h1, h2): float(transition[i][j])
            for i, h1 in enumerate(hidden)
            for j, h2 in enumerate(hidden)
        },
        emission_probs={
            (h, o): float(emission[i][j])
            for i, h in enumerate(hidden)
            for j, o in enumerate(observed)
        },
        hidden_states=hidden,
        observable_states=observed,
    )


# ======================================================================
# Public interface
# ======================================================================


@overload
def mvr_forward_backward(
    model: HiddenMarkovModel | ConstrainedGraphicalModel,
    observed: Sequence[Any] | dict[int, Any],
    *,
    time_horizon: int | None = ...,
    dtype: torch.dtype = ...,
    device: Device = ...,
    return_augmented: Literal[False] = ...,
) -> tuple[torch.Tensor, torch.Tensor, float]: ...


@overload
def mvr_forward_backward(
    model: HiddenMarkovModel | ConstrainedGraphicalModel,
    observed: Sequence[Any] | dict[int, Any],
    *,
    time_horizon: int | None = ...,
    dtype: torch.dtype = ...,
    device: Device = ...,
    return_augmented: Literal[True],
) -> tuple[torch.Tensor, torch.Tensor, float, list[torch.Tensor]]: ...


def mvr_forward_backward(
    model: HiddenMarkovModel | ConstrainedGraphicalModel,
    observed: Sequence[Any] | dict[int, Any],
    *,
    time_horizon: int | None = None,
    dtype: torch.dtype = torch.float64,
    device: Device = "cpu",
    return_augmented: bool = False,
) -> (
    tuple[torch.Tensor, torch.Tensor, float]
    | tuple[torch.Tensor, torch.Tensor, float, list[torch.Tensor]]
):
    """Constrained forward-backward on the augmented chain.

    Computes the posterior over hidden states given the observations **and** the
    fact that the hidden path satisfies every constraint.

    Parameters
    ----------
    model : HiddenMarkovModel or ConstrainedGraphicalModel (of an HMM)
        Hidden Markov model with ``"mvr"`` constraints (a bare HMM has none).
        The MVRs come from its ``"mvr"`` representation.
    observed : list or dict
        Observed sequence in external observed-state labels, either a dense list
        timed by position or a sparse ``{time: label}`` map. A time with no
        observation still consumes a transition and still drives every MVR
        active there.
    time_horizon : int, optional
        Number of time steps. Defaults to ``len(observed)`` for a dense list and
        is required for a map.
    dtype : torch.dtype, optional
        Floating dtype for torch tensors. Defaults to ``float64``, unlike
        Viterbi: the spread within a message grows with the horizon.
    device : str or torch.device, optional
        Torch device.
    return_augmented : bool, optional
        If ``True``, also return the per-time posterior over the full augmented
        state, as a list of tensors shaped ``(K,) + dims(t)``.

    Returns
    -------
    gamma : torch.Tensor
        ``(T, K)`` posterior over hidden states, mediation summed out.
    xi : torch.Tensor
        ``(T - 1, K, K)`` posterior over consecutive hidden-state pairs, indexed
        ``[t, h_prev, h_curr]`` for the transition into time ``t + 1``.
    loglik : float
        ``log P(observed, constraints satisfied | theta)``.
    gamma_augmented : list[torch.Tensor], optional
        Returned when ``return_augmented`` is ``True``.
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

    gamma, _, loglik, xi, gamma_augmented = _forward_backward(
        ctx, want_xi=True, want_augmented=return_augmented
    )

    # want_xi gives an xi, and want_augmented the augmented posteriors.
    if return_augmented:
        return gamma, xi, loglik, cast(list[torch.Tensor], gamma_augmented)

    return gamma, xi, loglik


def mvr_baum_welch(
    model: HiddenMarkovModel | ConstrainedGraphicalModel,
    observations: Iterable[Sequence[Any] | dict[int, Any]],
    *,
    time_horizons: int | Iterable[int | None] | None = None,
    max_iter: int = 50,
    tol: float = 1e-6,
    pseudocount: float = 1e-8,
    update: Iterable[str] = ("start", "transition", "emission"),
    dtype: torch.dtype = torch.float64,
    device: Device = "cpu",
    verbose: bool = False,
) -> LearningResults:
    """Fit an HMM by EM, conditioning on the MVR constraints being satisfied.

    Maximizes ``sum_i log P(y_i, constraints satisfied | theta)`` over a batch
    of sequences. The constraint enters the E-step -- expected counts are taken
    under the posterior restricted to feasible paths -- and the M-step is then
    the ordinary normalization of those counts.

    WARNING: Entries that are zero in ``model``'s HMM are treated as structural and stay
    zero; a ``UserWarning`` will be raised in this case.

    Parameters
    ----------
    model : HiddenMarkovModel or ConstrainedGraphicalModel (of an HMM)
        Hidden Markov model with ``"mvr"`` constraints (a bare HMM has none).
        It is not modified. The MVRs are built once, from its ``"mvr"``
        representation, and kept for every iteration: the re-estimated HMMs
        keep the hidden-state order, so the MVRs stay aligned.
    observations : sequence
        Observed sequences, each a dense list or a sparse ``{time: label}`` map.
    time_horizons : int or sequence of int, optional
        Horizon per sequence. A single int applies to all. Required for any
        sequence given as a map.
    max_iter : int, optional
        Maximum EM iterations. One iteration is one E step followed by one M
        step.
    tol : float, optional
        Stop when the total log-likelihood changes by less than this. Stopping
        without reaching it warns. Pass ``0`` to run exactly ``max_iter``
        iterations without that warning.
    pseudocount : float, optional
        Added to expected counts on their support before normalizing.
    update : tuple of str, optional
        Which parameter blocks the M-step rewrites; the rest are carried over
        unchanged.
    dtype : torch.dtype, optional
        Floating dtype for torch tensors.
    device : str or torch.device, optional
        Torch device.
    verbose : bool, optional
        Print the log-likelihood each iteration.

    Returns
    -------
    LearningResults
        ``model``: the fitted HMM, with the label indexing of the input
        preserved.  ``history``: the total log-likelihood at the **start** of
        each iteration, so ``history[0]`` scores the model passed in.
        ``iterations``: the number of M steps applied.  The termination
        condition is ``"converged"`` (``history[-1]`` scores the returned
        model exactly), ``"fixed_iterations"`` (``tol <= 0``: the ``max_iter``
        iterations asked for were run) or ``"max_iterations"`` (status
        ``"aborted"``: ``max_iter`` stopped EM before it reached ``tol``).
        After ``max_iter`` iterations one further update was applied, so the
        model is a step ahead of ``history[-1]``.  See
        :mod:`conin.algorithms.learning.results`.
    """
    start_time = time.perf_counter()
    unknown = set(update) - {"start", "transition", "emission"}

    if unknown:
        raise InvalidInputError(f"Unknown update targets: {sorted(unknown)}")

    observations = list(observations)

    if not observations:
        raise InvalidInputError("observations must contain at least one sequence.")

    horizons = _resolve_time_horizons(observations, time_horizons)

    hmm, constraints = _model_parts(model)

    K = hmm.num_hidden_states
    num_observed = hmm.num_observable_states

    masks = _support_masks(hmm)

    # Neither the MVR factors nor the augmented axes depend on the parameters,
    # so they are built once per distinct horizon and reused every iteration.
    static_cache: dict[int, dict[str, Any]] = {}
    history: list[float] = []
    converged = False
    iterations = 0

    for iteration in range(max_iter):
        init_counts = torch.zeros(K, dtype=ACCUM_DTYPE, device=device)
        trans_counts = torch.zeros((K, K), dtype=ACCUM_DTYPE, device=device)
        emit_counts = torch.zeros((K, num_observed), dtype=ACCUM_DTYPE, device=device)
        total_loglik = 0.0

        for index, (observed, horizon) in enumerate(zip(observations, horizons)):
            try:
                T, _ = _resolve_horizon(observed, horizon)

                if T not in static_cache:
                    static_cache[T] = _build_static_context(
                        constraints, K, T, log=True, dtype=dtype, device=device
                    )

                counts = _e_step_counts(
                    _build_sumprod_ctx(
                        hmm,
                        constraints,
                        observed,
                        time_horizon=horizon,
                        dtype=dtype,
                        device=device,
                        static=static_cache[T],
                    )
                )
            except InvalidInputError as exc:
                # Keep the type: InfeasibleQueryError says no path is feasible.
                raise type(exc)(f"Sequence {index}: {exc}") from exc

            init_counts += counts[0]
            trans_counts += counts[1]
            emit_counts += counts[2]
            total_loglik += counts[3]

        slack = 1e-6 * max(1.0, abs(history[-1])) if history else 0.0

        if history and total_loglik < history[-1] - slack:
            warnings.warn(
                f"Log-likelihood decreased at iteration {iteration}: "
                f"{history[-1]} -> {total_loglik}. EM on this objective is "
                f"monotone, so this indicates a numerical problem; try "
                f"dtype=torch.float64.",
                UserWarning,
                stacklevel=2,
            )

        history.append(total_loglik)

        if verbose:
            print(f"EM iter {iteration:3d}  loglik = {total_loglik:.10f}")

        # Break before the M step, so history[-1] scores exactly the model returned.
        if len(history) > 1 and abs(history[-1] - history[-2]) < tol:
            converged = True
            break

        hmm = _m_step(
            hmm,
            (init_counts, trans_counts, emit_counts),
            masks,
            pseudocount,
            update,
        )
        iterations += 1

    tc, message = em_termination(
        name="EM", converged=converged, history=history, max_iter=max_iter, tol=tol
    )
    return LearningResults(
        model=hmm,
        history=history,
        iterations=iterations,
        termination_condition=tc,
        termination_message=message,
        solve_time=time.perf_counter() - start_time,
    )


def _resolve_time_horizons(
    observations: list[Any], time_horizons: int | Iterable[int | None] | None
) -> list[int | None]:
    """Normalize the horizon argument to one entry per sequence."""
    if time_horizons is None:
        return [None] * len(observations)

    if isinstance(time_horizons, (int, np.integer)):
        return [int(time_horizons)] * len(observations)

    horizons = list(time_horizons)

    if len(horizons) != len(observations):
        raise InvalidInputError(
            f"time_horizons has {len(horizons)} entries but there are "
            f"{len(observations)} sequences."
        )

    return horizons

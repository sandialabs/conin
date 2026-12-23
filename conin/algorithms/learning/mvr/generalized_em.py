"""Generalized EM for the conditional likelihood P(observations | constraints)."""

import time
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from typing import Any

import torch

from conin.constrained_models import ConstrainedGraphicalModel
from conin.exceptions import InvalidInputError
from conin.graphical_models import HiddenMarkovModel
from conin.algorithms.learning.results import LearningResults, _em_termination
from conin.util.progress import Progress

from conin.algorithms.util.mvr_kernels import (
    ACCUM_DTYPE,
    _build_static_context,
    _build_sumprod_ctx,
    _forward_messages,
    _hmm_to_torch,
    _model_parts,
    _resolve_horizon,
)
from .baum_welch import (
    _e_step_counts,
    _normalize_on_support,
    _parameters,
    _rebuild_hmm,
    _resolve_time_horizons,
    _support_masks,
)


def _parameter_context(
    ctx: dict[str, Any], log_params: Sequence[torch.Tensor]
) -> dict[str, Any]:
    """Attach current parameters to a context with fixed observation indices."""
    start, transition, emission = log_params
    weights = torch.zeros_like(ctx["log_emit_weights"])
    if ctx["observed_index"]:
        times, observed = zip(*ctx["observed_index"].items())
        weights[list(times)] = emission[:, list(observed)].T
    return dict(
        ctx,
        log_start_vec=start,
        transition_mat=transition.exp(),
        log_transition_mat=transition,
        log_transition_t=transition.T.contiguous(),
        log_emit_weights=weights,
    )


def _constraint_statistics(
    log_params: Sequence[torch.Tensor],
    contexts: Mapping[int, dict[str, Any]],
    multiplicities: Mapping[int, int],
    *,
    counts: bool = False,
) -> tuple[list[torch.Tensor], torch.Tensor]:
    """Sum constraint-only statistics with one pass per distinct horizon."""
    total = [torch.zeros_like(p, dtype=ACCUM_DTYPE) for p in log_params[:2]]
    normalizer = torch.zeros((), dtype=ACCUM_DTYPE, device=log_params[0].device)
    for horizon, base in contexts.items():
        ctx = _parameter_context(base, log_params)
        if counts:
            initial, transition, _, score = _e_step_counts(ctx)
            total[0] += multiplicities[horizon] * initial
            total[1] += multiplicities[horizon] * transition
        else:
            alpha, shift = _forward_messages(ctx)
            score = shift + torch.logsumexp(alpha[-1].reshape(-1), dim=0)
        normalizer += multiplicities[horizon] * score
    return total, normalizer


def _surrogate(
    log_params: Sequence[torch.Tensor],
    counts: Sequence[torch.Tensor],
    normalizer: torch.Tensor,
) -> torch.Tensor:
    return (
        sum((p[c > 0] * c[c > 0]).sum() for p, c in zip(log_params, counts))
        - normalizer
    )


def _chain_gradient(
    log_params: Sequence[torch.Tensor],
    data_counts: Sequence[torch.Tensor],
    prior_counts: Sequence[torch.Tensor],
    update: Iterable[str],
) -> list[torch.Tensor]:
    """Gradient of the conditional surrogate in start and transition logits."""
    gradients = []
    for name, p, data, prior in zip(
        ("start", "transition"), log_params, data_counts, prior_counts
    ):
        difference = data - prior
        gradient = difference - p.exp() * difference.sum(dim=-1, keepdim=True)
        gradients.append(
            gradient.to(p.dtype) if name in update else torch.zeros_like(p)
        )
    return gradients


def _mvr_generalized_em(
    model: HiddenMarkovModel | ConstrainedGraphicalModel,
    observations: list[Sequence[Any] | dict[int, Any]],
    o: Any,
    progress: Progress,
) -> LearningResults:
    """Fit ``sum_i log P(y_i | constraints)`` by generalized EM, starting from ``model``.

    Emissions take the closed-form update; the start and transition
    probabilities take up to ``inner_max_iterations`` gradient steps per
    iteration.  A failed line search stops the learner with termination
    condition ``"stalled"`` (status ``"warning"``) and returns the last
    accepted parameters, which ``history[-1]`` then scores.
    ``max_iterations=0`` returns the model unchanged (``"fixed_iterations"``,
    empty ``history``).  The options are those of
    :class:`conin.options.MVRGeneralizedEMLearnOptions`.
    """
    time_horizons = o.time_horizons
    max_iter = o.max_iterations
    tol = o.tolerance
    pseudocount = o.pseudocount
    update = o.update
    dtype = torch.float64 if o.dtype is None else o.dtype
    device = o.device
    inner_max_iter = o.inner_max_iterations
    inner_tol = o.inner_tolerance
    step_size = o.step_size
    max_backtracks = o.max_backtracks
    start_time = time.perf_counter()
    horizons = _resolve_time_horizons(observations, time_horizons)
    hmm, constraints = _model_parts(model)
    emission_support = _support_masks(hmm)["emission"]
    log_params = list(_hmm_to_torch(hmm, log=True, dtype=dtype, device=device))

    contexts: list[dict[str, Any]] = []
    prior_contexts: dict[int, dict[str, Any]] = {}
    for index, (observed, horizon) in enumerate(zip(observations, horizons)):
        try:
            T, _ = _resolve_horizon(observed, horizon)
            if T not in prior_contexts:
                static = _build_static_context(
                    constraints,
                    hmm.num_hidden_states,
                    T,
                    log=True,
                    dtype=dtype,
                    device=device,
                )
                prior_contexts[T] = _build_sumprod_ctx(
                    hmm,
                    constraints,
                    {},
                    time_horizon=T,
                    dtype=dtype,
                    device=device,
                    static=static,
                )
            contexts.append(
                _build_sumprod_ctx(
                    hmm,
                    constraints,
                    observed,
                    time_horizon=T,
                    dtype=dtype,
                    device=device,
                    static=prior_contexts[T],
                )
            )
        except InvalidInputError as exc:
            # Keep the type: InfeasibleQueryError says no path is feasible.
            raise type(exc)(f"Sequence {index}: {exc}") from exc
    multiplicities = Counter(ctx["T"] for ctx in contexts)

    n = len(observations)
    history: list[float] = []
    converged = failed = False
    iterations = 0
    for iteration in range(max_iter + 1):
        if iteration == max_iter and not failed:
            break
        data_counts = [torch.zeros_like(p, dtype=ACCUM_DTYPE) for p in log_params]
        joint = 0.0
        for index, ctx in enumerate(contexts):
            try:
                counts = _e_step_counts(_parameter_context(ctx, log_params))
            except InvalidInputError as exc:
                raise type(exc)(f"Sequence {index}: {exc}") from exc
            for dest, source in zip(data_counts, counts[:3]):
                dest += source
            joint += counts[3]
        _, normalizer = _constraint_statistics(
            log_params, prior_contexts, multiplicities
        )
        likelihood = joint - float(normalizer)
        history.append(likelihood)
        progress(f"Iteration {iteration}: log-likelihood {likelihood:.10g}")
        if failed:
            break
        if len(history) > 1 and abs(history[-1] - history[-2]) < tol:
            converged = True
            break

        if "emission" in update:
            # Smoothed on summed counts, matching the pseudocount scale of Baum-Welch.
            emission = _normalize_on_support(
                data_counts[2].cpu().numpy(),
                emission_support,
                pseudocount,
                log_params[2].exp().cpu().numpy(),
            )
            log_params[2] = torch.as_tensor(emission, dtype=dtype, device=device).log()
        data_counts = [c / n for c in data_counts]
        iterations += 1

        for _ in range(inner_max_iter):
            prior_counts, normalizer = _constraint_statistics(
                log_params, prior_contexts, multiplicities, counts=True
            )
            value = _surrogate(log_params, data_counts, normalizer / n)
            gradient = _chain_gradient(
                log_params, data_counts, [c / n for c in prior_counts], update
            )
            if max(float(g.abs().max()) for g in gradient) <= inner_tol:
                break
            norm_sq = sum(g.to(ACCUM_DTYPE).square().sum() for g in gradient)
            step = step_size
            for _ in range(max_backtracks):
                candidate = [
                    torch.log_softmax(p + step * g, dim=-1) if name in update else p
                    for name, p, g in zip(("start", "transition"), log_params, gradient)
                ] + [log_params[2]]
                try:
                    _, candidate_z = _constraint_statistics(
                        candidate, prior_contexts, multiplicities
                    )
                    candidate_value = _surrogate(
                        candidate, data_counts, candidate_z / n
                    )
                except InvalidInputError:
                    candidate_value = value.new_tensor(-torch.inf)
                if (
                    torch.isfinite(candidate_value)
                    and candidate_value >= value + 1e-4 * step * norm_sq
                ):
                    break
                step *= 0.5
            else:
                failed = True
                break
            log_params = candidate
            if float(candidate_value - value) <= inner_tol * max(
                1.0, abs(float(value))
            ):
                break

    tc, message = _em_termination(
        name="GEM",
        converged=converged,
        stalled=failed,
        history=history,
        max_iter=max_iter,
        tol=tol,
    )
    if max_iter:
        current = _parameters(hmm)
        hmm = _rebuild_hmm(
            hmm,
            *(
                p.exp().cpu().tolist() if name in update else old
                for name, p, old in zip(
                    ("start", "transition", "emission"), log_params, current
                )
            ),
        )
    return LearningResults(
        model=hmm,
        history=history,
        iterations=iterations,
        termination_condition=tc,
        termination_message=message,
        solve_time=time.perf_counter() - start_time,
    )

"""
Forward-filtering backward-sampling over the augmented chain. Draws hidden-state
paths from the posterior given the observations and the fact that the path satisfies
every constraint.
"""

import math
from collections.abc import Sequence
from typing import Any

import numpy as np
import torch

from conin.constrained_models import ConstrainedGraphicalModel
from conin.graphical_models import HiddenMarkovModel

from conin.algorithms.sampling.results import Sample
from conin.algorithms.util.mvr_kernels import (
    NEG_INF,
    Device,
    _build_sumprod_ctx,
    _decode_dynamic_augmented_path,
    _dest_at,
    _forward_messages,
    _model_parts,
)

# ======================================================================
# Helpers
# ======================================================================


def _draw(
    log_weights: torch.Tensor, num_samples: int, generator: "torch.Generator | None"
) -> torch.Tensor:
    """Draw flat indices from log-weights, independently per row."""
    weights = (log_weights - log_weights.amax(dim=-1, keepdim=True)).exp()

    # Without replacement=True, multinomial returns zero-probability categories.
    return torch.multinomial(
        weights, num_samples, replacement=True, generator=generator
    )


def _backward_sample(
    ctx: dict[str, Any],
    log_alpha: list[torch.Tensor],
    start_flat: torch.Tensor,
    start_time: int,
    *,
    generator: "torch.Generator | None",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Sample augmented states back to ``0`` from the indices at ``start_time``."""
    K = ctx["K"]
    N = int(start_flat.shape[0])
    device = ctx["device"]

    hidden = torch.empty((N, start_time + 1), dtype=torch.long, device=device)
    mediation = torch.empty((N, start_time + 1), dtype=torch.long, device=device)

    total = math.prod(ctx["dims_by_time"][start_time])
    hidden[:, start_time] = torch.div(start_flat, total, rounding_mode="floor")
    mediation[:, start_time] = start_flat % total

    # The update must land on the successor: an equality test, not a scatter.
    for t in range(start_time - 1, -1, -1):
        prev_total = math.prod(ctx["dims_by_time"][t])

        h_next = hidden[:, t + 1]
        dest = _dest_at(ctx, t + 1)

        reachable = dest[h_next] == mediation[:, t + 1].unsqueeze(1)

        log_transition = ctx["log_transition_mat"][:, h_next].T

        log_w = log_alpha[t].unsqueeze(0) + log_transition.unsqueeze(2)
        log_w = log_w.masked_fill(~reachable.unsqueeze(1), NEG_INF)

        flat = _draw(log_w.reshape(N, K * prev_total), 1, generator).squeeze(1)

        hidden[:, t] = torch.div(flat, prev_total, rounding_mode="floor")
        mediation[:, t] = flat % prev_total

    return hidden, mediation


def _decode_samples(
    ctx: dict[str, Any], hidden: torch.Tensor, mediation: torch.Tensor
) -> list[list[dict[str, Any]]]:
    """Decode each sample's augmented indices into the per-time dictionary form."""
    hidden = hidden.cpu().numpy()
    mediation = mediation.cpu().numpy()

    # Unravel once per time over every sample; only the label lookup is per-sample.
    coords_at = [
        np.unravel_index(mediation[:, t], dims) if dims else ()
        for t, dims in enumerate(ctx["dims_by_time"])
    ]

    return [
        _decode_dynamic_augmented_path(
            [
                (hidden[n, t],) + tuple(axis[n] for axis in coords_at[t])
                for t in range(ctx["T"])
            ],
            ctx["active_by_time"],
            ctx["mvr_infos"],
        )
        for n in range(hidden.shape[0])
    ]


# ======================================================================
# FFBS
# ======================================================================


def _mvr_sample(
    model: HiddenMarkovModel | ConstrainedGraphicalModel,
    observed: Sequence[Any] | dict[int, Any],
    *,
    num_samples: int = 1,
    time_horizon: int | None = None,
    dtype: torch.dtype = torch.float64,
    device: Device = "cpu",
    generator: "torch.Generator | None" = None,
    return_indices: bool = False,
    return_augmented: bool = False,
) -> list[list[Any]] | tuple[Any, ...]:
    """Sample hidden paths from an MVR-constrained hidden Markov model.

    Draws ``num_samples`` independent paths from ``P(x | observed, constraints
    satisfied)`` via FFBS.  This is ``sample(method="mvr_ffbs")``
    (:func:`conin.algorithms.sampling.sample`), which validates the options
    and returns ``SampleResults``; this function does not check its keyword
    arguments.

    ``generator`` must live on ``device``. Unlike ``mvr_viterbi``,
    ``return_augmented`` defaults to ``False``: decoding mediation labels is a
    per-sample Python loop and is rarely wanted for a whole batch.

    Parameters
    ----------
    model : HiddenMarkovModel or ConstrainedGraphicalModel (of an HMM)
        Hidden Markov model with ``"mvr"`` constraints (a bare HMM has none).
        The MVRs come from its ``"mvr"`` representation.
    observed : list or dict
        Observed sequence in external observed-state labels, either a dense list
        timed by position or a sparse ``{time: label}`` map. A time with no
        observation still consumes a transition and still drives every MVR active
        there.
    num_samples : int, optional
        Number of paths to draw.
    time_horizon : int, optional
        Number of time steps. Defaults to ``len(observed)`` for a dense list and is
        required for a map.
    dtype : torch.dtype, optional
        Floating dtype for torch tensors. Defaults to ``float64``, as in
        ``learn(method="mvr_baum_welch")``.
    device : str or torch.device, optional
        Torch device.
    generator : torch.Generator, optional
        Generator for the draws, for reproducibility.
    return_indices : bool, optional
        If ``True``, also return the sampled hidden states as integer indices.
    return_augmented : bool, optional
        If ``True``, also return the decoded augmented path of each sample.

    Returns
    -------
    paths : list[list]
        ``num_samples`` hidden-state paths in external labels.
    indices : torch.Tensor, optional
        ``(num_samples, T)`` hidden-state indices, returned when
        ``return_indices`` is ``True``.
    augmented : list[list[dict]], optional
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

    log_alpha, _ = _forward_messages(ctx)

    # log_alpha[T-1] carries every factor: no window can end past T-1.
    start_flat = _draw(log_alpha[ctx["T"] - 1].reshape(-1), num_samples, generator)

    hidden, mediation = _backward_sample(
        ctx,
        log_alpha,
        start_flat,
        ctx["T"] - 1,
        generator=generator,
    )

    hidden_to_external = ctx["matvec"].hidden_states
    paths = [[hidden_to_external[h] for h in row] for row in hidden.tolist()]

    result: tuple[Any, ...] = (paths,)

    if return_indices:
        result += (hidden,)

    if return_augmented:
        result += (_decode_samples(ctx, hidden, mediation),)

    return result[0] if len(result) == 1 else result


def _mvr_ffbs_draws(
    model: ConstrainedGraphicalModel,
    observed: Sequence[Any] | dict[int, Any],
    stop: int,
    num_samples: int,
    options: Any,
    rng: np.random.Generator,
) -> list[Any]:
    """``sample(method="mvr_ffbs")``: ``num_samples`` samples of ``P(hidden | observed, C)``.

    The torch generator of the draws is seeded from ``rng``, so the same
    ``rng`` gives the same samples.

    Raises
    ------
    InfeasibleQueryError
        If no path satisfies the constraints.
    """
    device = torch.device(options.device)
    generator = torch.Generator(device=device)
    generator.manual_seed(int(rng.integers(2**63 - 1)))
    paths, *rest = _mvr_sample(
        model,
        observed if isinstance(observed, dict) else list(observed),
        num_samples=num_samples,
        time_horizon=stop + 1,
        dtype=torch.float64 if options.dtype is None else options.dtype,
        device=device,
        generator=generator,
        return_indices=True,
        return_augmented=options.return_augmented,
    )
    augmented = rest[1] if options.return_augmented else [None] * len(paths)
    return [Sample(states=p, augmented=a) for p, a in zip(paths, augmented)]

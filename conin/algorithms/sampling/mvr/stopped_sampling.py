"""
Constrained stopped sampling. Draws a stopping time from the first-satisfaction-time
distribution of a designated target MVR, then draws the hidden-state prefix running
up to that time.
"""

from collections.abc import Sequence
from typing import Annotated, Any, Literal, TypeVar, overload

import torch

from pydantic import Field

from conin.options.arguments import validated
from conin.constrained_models import ConstrainedGraphicalModel
from conin.graphical_models import HiddenMarkovModel
from conin.constraints.mvr import BaseMVR, mvr_sattime
from conin.exceptions import InfeasibleQueryError

from conin.algorithms.util.mvr_kernels import NEG_INF, Device, _model_parts
from conin.algorithms.other_queries.mvr.sat_time import (
    _resolve_target,
    mvr_satisfaction_time,
)
from .ffbs import _draw, _mvr_sample

M = TypeVar("M", bound=BaseMVR)

# ======================================================================
# Stopped sampling
# ======================================================================


def _with_time_range(mvr: M, time_range: Sequence[int] | None) -> M:
    """Return a shallow copy of ``mvr`` with another time range; ``mvr`` is unchanged.

    Unlike ``mvr_timerange``, this neither rebuilds nor
    prunes the MVR, so the mediation axes (and the sampling draws) stay those
    of ``mvr``.  The copy shares the read-only array representation.
    """
    return mvr._replace(_time_range=None if time_range is None else list(time_range))


@overload
def mvr_stopped_sample(
    model: HiddenMarkovModel | ConstrainedGraphicalModel,
    observed: Sequence[Any] | dict[int, Any],
    *,
    target: int | str,
    num_samples: int = ...,
    min_length: int | None = ...,
    time_horizon: int | None = ...,
    dtype: torch.dtype = ...,
    device: Device = ...,
    generator: "torch.Generator | None" = ...,
    return_times: Literal[False] = ...,
) -> list[list[Any]]: ...


@overload
def mvr_stopped_sample(
    model: HiddenMarkovModel | ConstrainedGraphicalModel,
    observed: Sequence[Any] | dict[int, Any],
    *,
    target: int | str,
    num_samples: int = ...,
    min_length: int | None = ...,
    time_horizon: int | None = ...,
    dtype: torch.dtype = ...,
    device: Device = ...,
    generator: "torch.Generator | None" = ...,
    return_times: Literal[True],
) -> tuple[list[list[Any]], torch.Tensor]: ...


@validated(skip=("target",))
def mvr_stopped_sample(
    model: HiddenMarkovModel | ConstrainedGraphicalModel,
    observed: Sequence[Any] | dict[int, Any],
    *,
    target: int | str,
    num_samples: Annotated[int, Field(ge=1)] = 1,
    min_length: Annotated[int, Field(ge=1)] | None = None,
    time_horizon: int | None = None,
    dtype: torch.dtype = torch.float64,
    device: "str | torch.device" = "cpu",
    generator: "torch.Generator | None" = None,
    return_times: bool = False,
) -> list[list[Any]] | tuple[list[list[Any]], torch.Tensor]:
    """Sample hidden-state prefixes that stop when a target MVR is first satisfied.

    Draws the satisfaction time ``tau`` of the ``target`` from its posterior distribution
    using ``mvr_satisfaction_time``, then samples a path from ``P(x[0..tau] | observed, all
    constraints, target first accepts at tau)``. The conditioning uses the whole
    observation set and every constraint over the whole horizon, so an observation
    later than ``tau`` still informs the sampled path.

    ``min_length`` bounds the length of the sampled path(s) from below.

    Parameters
    ----------
    model : HiddenMarkovModel or ConstrainedGraphicalModel (of an HMM)
        Hidden Markov model with ``"mvr"`` constraints (a bare HMM has none). It
        is not modified, and neither are its MVRs.  The MVRs come from its
        ``"mvr"`` representation.
    observed : list or dict
        Observed sequence in external observed-state labels, either a dense list
        timed by position or a sparse ``{time: label}`` map.
    target : int or str
        Index into the model's constraints (negative allowed) or an MVR ``name``.
    num_samples : int, optional
        Number of prefixes to draw.
    min_length : int, optional
        Shortest prefix to allow. Stopping times below it are dropped and the rest
        renormalized; raises if that leaves no mass.
    time_horizon : int, optional
        Number of time steps. Defaults to ``len(observed)`` for a dense list and is
        required for a map.
    dtype : torch.dtype, optional
        Floating dtype for torch tensors.
    device : str or torch.device, optional
        Torch device.
    generator : torch.Generator, optional
        Generator for the draws, for reproducibility.
    return_times : bool, optional
        If ``True``, also return the sampled stopping times.

    Returns
    -------
    paths : list[list]
        ``num_samples`` hidden-state paths in external labels, of varying length.
        ``len(paths[n]) - 1`` is the stopping time of sample ``n``.
    times : torch.Tensor, optional
        ``(num_samples,)`` sampled stopping times, returned when ``return_times``
        is ``True``.
    """
    model = ConstrainedGraphicalModel.ensure(model, HiddenMarkovModel)
    _, constraints = _model_parts(model)
    index = _resolve_target(constraints, target)

    # A no-op for the satisfaction-time pass, load-bearing for the path pass.
    prefix_free = constraints[index]

    if not prefix_free.prefix:
        # mvr_sattime sets the tag but, like every operator, drops the window.
        prefix_free = _with_time_range(
            mvr_sattime(constraints[index]), constraints[index].time_range
        )

    constraints[index] = prefix_free

    # The constraints are now built MVRs, so the derived models call no factories.
    model = model.with_constraints(constraints)

    times, _, log_weights = mvr_satisfaction_time(
        model,
        observed,
        target=index,
        time_horizon=time_horizon,
        dtype=dtype,
        device=device,
        return_log_weights=True,
    )

    if min_length is not None:
        # A prefix ending at tau has length tau + 1. Masking log weights rather
        # than probs matters: a far tail is already exactly 0 once normalized.
        keep = torch.as_tensor(
            [t >= min_length - 1 for t in times], device=log_weights.device
        )
        log_weights = log_weights.masked_fill(~keep, NEG_INF)

        if not torch.isfinite(log_weights.max()):
            raise InfeasibleQueryError(
                f"min_length={min_length} leaves no feasible stopping time in the "
                f"target's window [{times[0]}, {times[-1]}]."
            )

    drawn = _draw(log_weights, num_samples, generator)
    sampled_times = torch.as_tensor(times, device=drawn.device)[drawn]

    paths: list[Any] = [None] * num_samples
    rows_by_time: dict[int, list[int]] = {}

    for row, tau in enumerate(sampled_times.tolist()):
        rows_by_time.setdefault(tau, []).append(row)

    # Narrowing to [a, tau] puts the target's evl exactly at tau and drops it after.
    for tau, rows in sorted(rows_by_time.items()):
        sub_constraints = list(constraints)
        sub_constraints[index] = _with_time_range(
            prefix_free, [int(times[0]), int(tau)]
        )
        sub_model = model.with_constraints(sub_constraints)

        sampled = _mvr_sample(
            sub_model,
            observed,
            num_samples=len(rows),
            time_horizon=time_horizon,
            dtype=dtype,
            device=device,
            generator=generator,
        )

        for row, path in zip(rows, sampled):
            paths[row] = path[: tau + 1]

    if return_times:
        return paths, sampled_times

    return paths

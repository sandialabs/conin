"""The options of each :func:`~conin.algorithms.learning.learn` method.

The options every learner has use the same names: ``max_iterations``,
``tolerance`` and ``progress``.
"""

from collections.abc import Sequence
from typing import Any, Literal

from pydantic import field_validator

from .base import Options, opt

_Block = Literal["start", "transition", "emission"]


class _EMOptions(Options):
    """The options both MVR learners take (a base class: not registered)."""

    time_horizons: int | Sequence[int | None] | None = opt(
        None,
        doc="The horizon of each sequence (one int for all); needed for a "
        "sequence given as a ``{time: label}`` dict.",
    )
    max_iterations: int = opt(50, ge=0, doc="Stop after this many iterations.")
    tolerance: float = opt(
        1e-6,
        allow_inf_nan=False,
        doc="Stop when the log-likelihood changes by less than this; ``0`` "
        "runs exactly ``max_iterations`` iterations.",
    )
    pseudocount: float = opt(
        1e-8,
        ge=0,
        allow_inf_nan=False,
        doc="Added to the expected counts before normalising.",
    )
    update: tuple[_Block, ...] = opt(
        ("start", "transition", "emission"),
        doc="The parameter blocks that are re-estimated; the rest are kept.",
    )
    dtype: Any = opt(None, doc="The torch dtype (default ``torch.float64``).")
    device: Any = opt("cpu", doc="The torch device.")
    progress: bool = opt(False, doc="Print the log-likelihood of each iteration.")

    @field_validator("update", mode="before")
    @classmethod
    def _update_as_tuple(cls, value: Any) -> Any:
        return tuple(value) if isinstance(value, list) else value


class MVRBaumWelchLearnOptions(_EMOptions):
    """``learn(method="mvr_baum_welch")``."""


class MVRGeneralizedEMLearnOptions(_EMOptions):
    """``learn(method="mvr_generalized_em")``."""

    inner_max_iterations: int = opt(
        10, ge=1, doc="Gradient steps on the start and transition per iteration."
    )
    inner_tolerance: float = opt(
        1e-6,
        ge=0,
        allow_inf_nan=False,
        doc="Stop the gradient steps when they gain less than this.",
    )
    step_size: float = opt(
        1.0, gt=0, allow_inf_nan=False, doc="The first step of the line search."
    )
    max_backtracks: int = opt(
        30, ge=1, doc="Halvings of the step before the line search gives up."
    )


class MCEMLearnOptions(Options):
    """``learn(method="mcem")``."""

    samples_per_iteration: int = opt(
        10, ge=1, doc="Feasible hidden sequences sampled per iteration."
    )
    max_iterations: int = opt(100, ge=0, doc="Stop after this many iterations.")
    tolerance: float = opt(
        1e-4,
        allow_inf_nan=False,
        doc="Stop when the samples' average log-probability changes by less "
        "than this; ``0`` runs exactly ``max_iterations`` iterations.",
    )
    start_tolerance: float = opt(
        1e-4, ge=0, doc="Added to each start count (see ``supervised_learning``)."
    )
    transition_tolerance: float = opt(1e-4, ge=0, doc="Added to each transition count.")
    emission_tolerance: float = opt(1e-4, ge=0, doc="Added to each emission count.")
    rng: Any = opt(
        None, doc="``None``, a seed or a ``numpy.random.Generator`` for the sampling."
    )
    progress: bool = opt(
        False, doc="Print the samples' average log-probability of each iteration."
    )

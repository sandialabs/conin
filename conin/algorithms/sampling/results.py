"""The results of :func:`~conin.algorithms.sampling.sample`.

``sample`` returns a :class:`SampleResults`, a frozen
:class:`~conin.algorithms.results.AlgorithmResults` (``termination_condition``,
``status``, ``termination_message`` and ``solve_time``) with

``samples``
    A tuple of :class:`Sample`, in the order they were drawn.
``num_requested``
    The number of samples asked for (``num_samples``).
``method``
    The method that drew them: the one given, or the default
    (:func:`~conin.algorithms.sampling.query.default_method`).  Pass it as
    ``method=`` to get the same draws for a seed in a later CONIN version,
    whose default may be a new, better method.

The termination condition is one of :data:`SAMPLE_TERMINATION_CONDITIONS`:

``"completed"`` (status ``"ok"``)
    The ``num_requested`` samples were drawn.
``"max_iterations"`` (``"aborted"``)
    Rejection sampling stopped at ``max_failures`` rejected draws, with the
    samples accepted until then (maybe none), as A* does at its limit in
    ``map_query``.
``"infeasible"`` (``"ok"``)
    The evidence or the constraints exclude every assignment (or leave only
    assignments of probability zero): there is nothing to sample from, and
    ``samples`` is empty.  Only methods that can prove it report it
    (``mvr_ffbs``, and ``rejection`` when the observations of an HMM have
    probability zero); rejection sampling that never accepts reports
    ``"max_iterations"``.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, ClassVar

from conin.algorithms.results import AlgorithmResults, TerminationCondition
from conin.util.frozen import freeze

__all__ = ["SAMPLE_TERMINATION_CONDITIONS", "Sample", "SampleResults"]

_TC = TerminationCondition

SAMPLE_TERMINATION_CONDITIONS: frozenset[TerminationCondition] = frozenset(
    {_TC.completed, _TC.max_iterations, _TC.infeasible}
)
"""The termination conditions a sampler may report."""


@dataclass(frozen=True, kw_only=True)
class Sample:
    """One sample, in the format of a MAP solution's ``states``.

    Attributes
    ----------
    states
        The sampled assignment: ``{node: state}`` for a Bayesian network
        (``{(node, t): state}`` for a DBN, over the times ``0..stop``), and
        for an HMM the hidden states (a list, or a dict keyed by time step if
        the observations were a dict).  With evidence, the evidence is not
        repeated in ``states``, as in ``map_query``.
    observed
        HMMs only, sampled without observations: the sampled observations
        (a list, one per hidden state); ``None`` otherwise.
    augmented
        ``mvr_ffbs`` with ``return_augmented=True`` only: the decoded
        augmented path (as ``map_query(method="mvr_viterbi")`` gives);
        ``None`` otherwise.
    """

    states: Any
    observed: Any = None
    augmented: Any = None

    def __post_init__(self) -> None:
        for name in ("states", "observed", "augmented"):
            object.__setattr__(self, name, freeze(getattr(self, name)))


@dataclass(frozen=True, kw_only=True)
class SampleResults(AlgorithmResults):
    """The result of :func:`~conin.algorithms.sampling.sample` (see :mod:`conin.algorithms.sampling.results`)."""

    TERMINATION_CONDITIONS: ClassVar[frozenset[TerminationCondition]] = (
        SAMPLE_TERMINATION_CONDITIONS
    )

    samples: Sequence[Sample] = ()
    """A tuple (a sequence passed in is converted)."""
    num_requested: int = 1
    method: str | None = None
    """The method that drew the samples (the default one if none was given)."""

    def __post_init__(self) -> None:
        object.__setattr__(self, "samples", tuple(self.samples))
        super().__post_init__()

    def _check(self) -> None:
        super()._check()
        tc, n = self.termination_condition, len(self.samples)
        if any(not isinstance(s, Sample) for s in self.samples):
            raise TypeError("SampleResults.samples must be Sample objects")
        if tc == _TC.completed and n != self.num_requested:
            raise ValueError(
                f"'completed' results need the {self.num_requested} samples "
                f"asked for (got {n})"
            )
        if tc == _TC.infeasible and n:
            raise ValueError(f"'infeasible' results cannot have samples (got {n})")
        if tc == _TC.max_iterations and n >= self.num_requested:
            raise ValueError(
                "'max_iterations' results need fewer than the "
                f"{self.num_requested} samples asked for (got {n})"
            )

    @property
    def states(self) -> list[Any]:
        """The ``states`` of every sample, as a list."""
        return [s.states for s in self.samples]

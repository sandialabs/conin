"""The results of the EM learners.

:func:`~conin.algorithms.learning.mvr.mvr_baum_welch`,
:func:`~conin.algorithms.learning.mvr.mvr_generalized_em` and
:func:`~conin.algorithms.learning.mcem` return a :class:`LearningResults`, a
frozen :class:`~conin.algorithms.results.AlgorithmResults`
(``termination_condition``, ``status``, ``termination_message``,
``solvetime``, ``extra``) with the learned ``model``, the objective's
``history`` and the number of ``iterations``.  The termination condition is
one of :data:`LEARNING_TERMINATION_CONDITIONS`:

``"converged"`` (status ``"ok"``)
    The objective changed by less than the tolerance.
``"fixed_iterations"`` (``"ok"``)
    A tolerance of zero or less (or ``max_iter=0``) asked for exactly
    ``max_iter`` iterations, and they were run.  Nothing was meant to
    converge, so this is success.
``"max_iterations"`` (``"aborted"``)
    A tolerance was given, and the iteration limit stopped the learner
    before it was reached.
``"stalled"`` (``"warning"``)
    The learner could not improve its objective further (the generalized
    EM's line search failed); ``model`` is the last accepted one.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, ClassVar

from conin.algorithms.results import AlgorithmResults, TerminationCondition

__all__ = ["LEARNING_TERMINATION_CONDITIONS", "LearningResults", "em_termination"]

_TC = TerminationCondition

LEARNING_TERMINATION_CONDITIONS: frozenset[TerminationCondition] = frozenset(
    {_TC.converged, _TC.fixed_iterations, _TC.max_iterations, _TC.stalled}
)
"""The termination conditions a learner may report."""


@dataclass(frozen=True, kw_only=True)
class LearningResults(AlgorithmResults):
    """The result of an EM learner (see :mod:`conin.algorithms.learning.results`).

    Attributes
    ----------
    model
        The learned model (a ``HiddenMarkovModel``).
    history : tuple of float
        The objective at the start of each iteration (the learner's
        docstring says which objective and how it lines up with ``model``).
    iterations : int
        The number of parameter updates applied to the starting model.
    """

    TERMINATION_CONDITIONS: ClassVar[frozenset[TerminationCondition]] = (
        LEARNING_TERMINATION_CONDITIONS
    )

    model: Any
    history: Sequence[float] = ()
    iterations: int = 0

    def __post_init__(self) -> None:
        object.__setattr__(self, "history", tuple(self.history))
        super().__post_init__()

    def _check(self) -> None:
        super()._check()
        if self.iterations < 0:
            raise ValueError(f"iterations must be >= 0 (got {self.iterations})")


def em_termination(
    *,
    name: str,
    converged: bool,
    stalled: bool = False,
    history: Sequence[float],
    max_iter: int,
    tol: float,
) -> tuple[TerminationCondition, str]:
    """The termination condition and message of an EM loop called ``name``."""
    if stalled:
        return _TC.stalled, (
            f"{name} stopped after {len(history)} evaluations: the line search "
            "found no improving step, so the last accepted model is returned."
        )
    if converged:
        return _TC.converged, (
            f"{name} converged: the objective changed by "
            f"{abs(history[-1] - history[-2]):.3e} < tol={tol} after "
            f"{len(history) - 1} iterations."
        )
    if tol <= 0 or max_iter == 0:
        return _TC.fixed_iterations, f"{name} ran the max_iter={max_iter} iterations."
    change = (
        f"; the last change was {abs(history[-1] - history[-2]):.3e}"
        if len(history) > 1
        else ""
    )
    return _TC.max_iterations, (
        f"{name} stopped at max_iter={max_iter} without reaching tol={tol}"
        f"{change}.  The returned model has had one more update than history "
        "records."
    )

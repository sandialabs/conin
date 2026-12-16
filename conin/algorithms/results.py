"""The results of CONIN's algorithms: a status and a termination condition.

Every algorithm that can stop short of its goal returns a subclass of
:class:`AlgorithmResults`: MAP queries return
:class:`~conin.algorithms.inference.results.MapQueryResults` and the EM
learners :class:`~conin.algorithms.learning.results.LearningResults`.  They
share

``termination_condition``
    A :class:`TerminationCondition`: why the algorithm stopped.  Each
    subclass lists the conditions it may report (``TERMINATION_CONDITIONS``);
    another one raises ``ValueError`` when the results are made.
``status``
    A :class:`SolverStatus`: whether the answer can be trusted.  It is not
    stored but follows from the termination condition (:data:`STATUS_OF`),
    so the two always agree.
``termination_message``
    A sentence about the termination condition for a person (the
    :data:`DEFAULT_MESSAGES` entry unless the algorithm gives a more precise
    one).
``solvetime``
    The time spent in the solver or the search, in seconds.
``extra``
    A ``Munch`` for values that a caller attaches to the results (for
    example the timings of an experiment).  CONIN itself does not use it.

The results are frozen dataclasses: derive changed ones with their
``replace`` method.  The lists and dicts of a MAP solution are read-only
copies too (``conin.util.frozen``), and a learned model is immutable like
every model.  Both enums are string enums, so they compare
equal to their strings (``results.status == "ok"``).
"""

import dataclasses
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any, ClassVar, Self

import munch


class SolverStatus(StrEnum):
    """Whether an algorithm gave an answer that can be trusted."""

    ok = "ok"
    """A definitive answer: what was asked for, or a proof that there is none."""
    warning = "warning"
    """An answer, but weaker than asked for (fewer solutions, or a learner that
    could not improve further)."""
    aborted = "aborted"
    """A limit stopped the algorithm; its answer may be suboptimal or missing."""
    error = "error"
    """The solver failed; there is no answer."""


class TerminationCondition(StrEnum):
    """Why an algorithm stopped (see :data:`STATUS_OF`)."""

    optimal = "optimal"
    """A MAP query found the solutions asked for (the best ``num_solutions``)."""
    infeasible = "infeasible"
    """The evidence and the constraints exclude every assignment."""
    zero_probability = "zero_probability"
    """Some assignments are allowed, but all of them have probability zero."""
    infeasible_or_zero_probability = "infeasible_or_zero_probability"
    """No solution, and the method cannot tell ``infeasible`` from
    ``zero_probability`` (it treats zeros of the model as constraints)."""
    insufficient_solutions = "insufficient_solutions"
    """Fewer solutions than asked for, but at least one."""
    converged = "converged"
    """A learner's objective changed by less than its tolerance."""
    stalled = "stalled"
    """A learner could not improve its objective further (for example a
    failed line search); the last accepted model is returned."""
    fixed_iterations = "fixed_iterations"
    """A learner ran exactly the iterations asked for: a tolerance of zero or
    less (or no iterations) means "run ``max_iter`` iterations", not
    "converge", so reaching them is success (unlike ``max_iterations``)."""
    max_iterations = "max_iterations"
    """An iteration limit stopped the algorithm before it reached its goal
    (convergence, or the solutions asked for)."""
    max_time = "max_time"
    """The algorithm stopped at its time limit."""
    max_prefixes = "max_prefixes"
    """A* stopped at ``max_prefixes`` open prefixes."""
    solver_error = "solver_error"
    """The solver failed (``termination_message`` has its error)."""
    unknown = "unknown"
    """The solver stopped for a reason CONIN does not know."""


_TC = TerminationCondition

STATUS_OF: dict[TerminationCondition, SolverStatus] = {
    _TC.optimal: SolverStatus.ok,
    _TC.infeasible: SolverStatus.ok,
    _TC.zero_probability: SolverStatus.ok,
    _TC.infeasible_or_zero_probability: SolverStatus.ok,
    _TC.insufficient_solutions: SolverStatus.warning,
    _TC.converged: SolverStatus.ok,
    _TC.stalled: SolverStatus.warning,
    _TC.fixed_iterations: SolverStatus.ok,
    _TC.max_iterations: SolverStatus.aborted,
    _TC.max_time: SolverStatus.aborted,
    _TC.max_prefixes: SolverStatus.aborted,
    _TC.solver_error: SolverStatus.error,
    _TC.unknown: SolverStatus.error,
}
"""The ``status`` of each ``termination_condition``."""

DEFAULT_MESSAGES: dict[TerminationCondition, str] = {
    _TC.optimal: "The solutions asked for were found.",
    _TC.infeasible: "The evidence or the constraints exclude every assignment.",
    _TC.zero_probability: "Every assignment allowed has probability zero.",
    _TC.infeasible_or_zero_probability: (
        "No assignment is allowed: the evidence or the constraints exclude "
        "every assignment, or the allowed ones have probability zero."
    ),
    _TC.insufficient_solutions: "Fewer solutions were found than asked for.",
    _TC.converged: "The objective changed by less than the tolerance.",
    _TC.stalled: "The objective could not be improved further.",
    _TC.fixed_iterations: "The fixed number of iterations asked for was run.",
    _TC.max_iterations: "The algorithm stopped at its iteration limit.",
    _TC.max_time: "The algorithm stopped at its time limit.",
    _TC.max_prefixes: "The search stopped at max_prefixes.",
    _TC.solver_error: "The solver failed.",
    _TC.unknown: "The solver stopped for an unknown reason.",
}
"""The ``termination_message`` used when the algorithm gives none."""


@dataclass(frozen=True, kw_only=True)
class AlgorithmResults:
    """The outcome of an algorithm: why it stopped, and whether to trust it.

    Subclasses add the answer (solutions, a learned model) and set
    ``TERMINATION_CONDITIONS`` to the conditions they may report; they can
    extend :meth:`_check` with rules that tie the answer to the condition.
    """

    TERMINATION_CONDITIONS: ClassVar[frozenset[TerminationCondition]] = frozenset(
        TerminationCondition
    )

    termination_condition: TerminationCondition
    termination_message: str = ""
    solvetime: float | None = None
    extra: munch.Munch = field(default_factory=munch.Munch, compare=False)

    def __post_init__(self) -> None:
        try:
            tc = TerminationCondition(self.termination_condition)
        except ValueError:
            raise ValueError(
                f"{self.termination_condition!r} is not a TerminationCondition"
            ) from None
        object.__setattr__(self, "termination_condition", tc)
        if not self.termination_message:
            object.__setattr__(self, "termination_message", DEFAULT_MESSAGES[tc])
        if not isinstance(self.extra, munch.Munch):
            object.__setattr__(self, "extra", munch.Munch(self.extra))
        self._check()

    def _check(self) -> None:
        """Raise ``ValueError`` if the results are inconsistent."""
        if self.termination_condition not in self.TERMINATION_CONDITIONS:
            raise ValueError(
                f"{type(self).__name__} cannot have termination condition "
                f"{self.termination_condition.value!r}"
            )

    @property
    def status(self) -> SolverStatus:
        """:data:`STATUS_OF` the termination condition."""
        return STATUS_OF[self.termination_condition]

    def replace(self, **changes: Any) -> Self:
        """A copy with ``changes`` (:func:`dataclasses.replace`), checked again.

        Changing the termination condition without a ``termination_message``
        resets the message to the new condition's default.  The copy gets its
        own ``extra`` (a shallow copy), so values attached to one do not show
        up on the other.
        """
        if "termination_condition" in changes and "termination_message" not in changes:
            changes["termination_message"] = ""
        changes.setdefault("extra", munch.Munch(self.extra))
        return dataclasses.replace(self, **changes)

    def to_dict(self) -> dict[str, Any]:
        """The fields, ``status`` and the ``extra`` values as a plain ``dict``.

        Nested results and solutions become dicts too; the ``extra`` values
        are added at the top level (they may not shadow a field).
        """
        out = {"status": self.status}
        for f in dataclasses.fields(self):
            if f.name != "extra":
                out[f.name] = _plain(getattr(self, f.name))
        for key, value in self.extra.items():
            if key in out:
                raise ValueError(f"extra key {key!r} shadows a field of the results")
            out[key] = _plain(value)
        return out


def _plain(value: Any) -> Any:
    """``value`` with dataclasses, tuples and Munches turned into dicts and lists."""
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        if hasattr(value, "to_dict"):
            return value.to_dict()
        return {
            f.name: _plain(getattr(value, f.name)) for f in dataclasses.fields(value)
        }
    if isinstance(value, dict):
        return {k: _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    return value

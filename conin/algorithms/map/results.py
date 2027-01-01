"""The results of MAP queries.

Every MAP query (:func:`~conin.algorithms.map.map_query` and the search
and solve functions it dispatches to) returns a :class:`MapQueryResults`, a
frozen :class:`~conin.algorithms.results.AlgorithmResults` with
``termination_condition``, ``status``, ``termination_message`` and
``solve_time`` (see :mod:`conin.algorithms.results`) and

``solutions``
    A tuple of :class:`MapSolution`, best first.
``solution``
    The best solution, the first of ``solutions`` (``None`` if there is none).
``num_requested``
    The number of solutions asked for (``num_solutions``, 1 by default).

A method that reports more subclasses :class:`MapQueryResults` (the integer
program's :class:`~conin.algorithms.map.full_map.pyomo.IntegerProgramResults`
adds ``cut_stats``) or :class:`MapSolution` (the network-flow integer
program's solutions add ``variables``, the MVR Viterbi's ``augmented``), in
the package of that method.

If the query has no solution (the evidence or the constraints exclude every
assignment, or leave only assignments of probability zero), ``solutions`` is
empty and the termination condition is one of :data:`NO_SOLUTION`:
``"infeasible"``, ``"zero_probability"``, or
``"infeasible_or_zero_probability"`` for the methods that cannot tell the two
apart (:func:`has_no_solution` tests for all three).  ``"optimal"`` means the
``num_requested`` best solutions were found, ``"insufficient_solutions"``
that fewer (but some) exist or were found; the results check this when they
are made, so a method cannot report a condition its solutions contradict.

Each method makes its results once: its solver or search fills in a
:class:`RawMapResults` (internal and mutable), and :func:`finish` makes the
:class:`MapQueryResults` from it, scoring the solutions and dropping those
of probability zero in one place.
"""

import dataclasses
import math
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, ClassVar, Self

from conin.graphical_models import HiddenMarkovModel
from conin.graphical_models.assignments import as_sequence
from conin.algorithms.results import (
    DEFAULT_MESSAGES,
    STATUS_OF,
    AlgorithmResults,
    SolverStatus,
    TerminationCondition,
)
from conin.algorithms.scoring.assignment import hmm_path_log_potential, log_potential
from conin.util.frozen import freeze

__all__ = [
    "DEFAULT_MESSAGES",
    "MAP_TERMINATION_CONDITIONS",
    "MapQueryResults",
    "MapSolution",
    "NO_SOLUTION",
    "STATUS_OF",
    "SolverStatus",
    "TerminationCondition",
    "has_no_solution",
]

_TC = TerminationCondition

NO_SOLUTION: frozenset[TerminationCondition] = frozenset(
    {_TC.infeasible, _TC.zero_probability, _TC.infeasible_or_zero_probability}
)
"""The termination conditions that prove the query has no solution."""

MAP_TERMINATION_CONDITIONS: frozenset[TerminationCondition] = NO_SOLUTION | {
    _TC.optimal,
    _TC.insufficient_solutions,
    _TC.max_iterations,
    _TC.max_time,
    _TC.max_prefixes,
    _TC.solver_error,
    _TC.unknown,
}
"""The termination conditions a MAP query may report."""


@dataclass(frozen=True, kw_only=True)
class MapSolution:
    """One solution of a MAP query.

    It is frozen, and its ``states`` (and the containers a subclass lists in
    ``FROZEN_FIELDS``) are read-only copies (``FrozenDict``/``FrozenList``, which compare equal to
    dicts and lists).

    Attributes
    ----------
    states
        The MAP assignment: ``{node: state}``, or for an HMM the hidden states
        (a list, or a dict keyed by time step if the observations were a dict).
    log_potential : float or None
        The score of the assignment together with the evidence:
        :func:`conin.algorithms.scoring.log_potential` of the model without
        its constraints.  For a Bayesian network, DBN or HMM it is
        ``log P(x, e)`` (for an HMM, ``log P(hidden, observed)``), for a
        Markov network the sum of the log factors, ``log P(x, e) + log Z``.
        It is not renormalised by the probability of the constraints, so it
        is comparable across methods.  For a marginal MAP query it is the
        log of the maximized marginal: the log of the sum of these scores'
        exponentials over the states of the variables summed out that satisfy
        the constraints, ``log P(q, e, C)`` (plus ``log Z`` for a Markov
        network), where ``C`` is the event that the constraints hold.  ``None``
        from the functions that solve a backend model directly
        (``solve_*_map_query_model``), which do not see the model.  It is
        never ``-inf``: the scoring drops a solution of probability zero.
    solver_objective : float or None
        The optimal objective value of the integer program, MINLP or toulbar2
        cost function network, in the backend's own scale (not comparable
        across methods); ``None`` for the other methods.
    """

    FROZEN_FIELDS: ClassVar[tuple[str, ...]] = ("states",)
    """The fields made read-only copies (a subclass adds its own)."""

    states: Any
    log_potential: float | None = None
    solver_objective: float | None = None

    def __post_init__(self) -> None:
        # Read-only copies (conin.util.frozen): they compare equal to the
        # lists and dicts passed in.
        for name in self.FROZEN_FIELDS:
            object.__setattr__(self, name, freeze(getattr(self, name)))


@dataclass(frozen=True, kw_only=True)
class MapQueryResults(AlgorithmResults):
    """The result of a MAP query (see :mod:`conin.algorithms.map.results`)."""

    TERMINATION_CONDITIONS: ClassVar[frozenset[TerminationCondition]] = (
        MAP_TERMINATION_CONDITIONS
    )

    solutions: Sequence[MapSolution] = ()
    """A tuple (a sequence passed in is converted)."""
    num_requested: int = 1

    def __post_init__(self) -> None:
        object.__setattr__(self, "solutions", tuple(self.solutions))
        super().__post_init__()

    def _check(self) -> None:
        super()._check()
        tc, n = self.termination_condition, len(self.solutions)
        name = tc.value
        if any(not isinstance(s, MapSolution) for s in self.solutions):
            raise TypeError("MapQueryResults.solutions must be MapSolution objects")
        if tc in NO_SOLUTION and n:
            raise ValueError(f"{name!r} results cannot have solutions (got {n})")
        if tc == _TC.optimal and n != self.num_requested:
            # A marginal MAP query or a single-solution method returns one
            # solution, which is all that is asked for.
            raise ValueError(
                f"'optimal' results need the {self.num_requested} solutions "
                f"asked for (got {n})"
            )
        if tc == _TC.insufficient_solutions and not 0 < n < self.num_requested:
            raise ValueError(
                "'insufficient_solutions' results need between 1 and "
                f"{self.num_requested - 1} solutions (got {n})"
            )
        if self.status == SolverStatus.error and n:
            raise ValueError(f"{name!r} results cannot have solutions (got {n})")

    @classmethod
    def of(
        cls,
        solutions: Iterable[MapSolution],
        *,
        solve_time: float | None,
        termination_condition: TerminationCondition = TerminationCondition.optimal,
        termination_message: str | None = None,
        num_requested: int | None = None,
        **fields: Any,
    ) -> Self:
        """The results (of this class) of ``solutions``.

        ``num_requested`` defaults to the number of solutions for
        ``"optimal"`` results and to 1 otherwise; ``fields`` are the other
        fields (those of a subclass).
        """
        solutions = tuple(solutions)
        if num_requested is None:
            optimal = termination_condition == TerminationCondition.optimal
            num_requested = max(len(solutions), 1) if optimal else 1
        return cls(
            solutions=solutions,
            solve_time=solve_time,
            termination_condition=termination_condition,
            termination_message=termination_message or "",
            num_requested=num_requested,
            **fields,
        )

    @property
    def solution(self) -> MapSolution | None:
        """The best solution (the first of ``solutions``), or ``None``."""
        return self.solutions[0] if self.solutions else None

    @property
    def has_no_solution(self) -> bool:
        """Whether the results prove that the query has no solution."""
        return self.termination_condition in NO_SOLUTION


def has_no_solution(results: MapQueryResults) -> bool:
    """Whether ``results`` prove that the query has no solution."""
    return results.termination_condition in NO_SOLUTION


# ---------------------------------------------------------------------
# Building results: every method fills in a RawMapResults, and finish()
# makes the MapQueryResults from it, once.
# ---------------------------------------------------------------------


@dataclass(kw_only=True)
class RawSolution:
    """A solution as a method found it, before :func:`finish` (mutable, internal).

    ``log_potential`` is a score the method computed itself (Viterbi, A* and
    the marginal MAP methods);
    ``finish`` replaces it when it scores the solutions on the model.
    ``fields`` are the fields of a :class:`MapSolution` subclass
    (``variables``, ``augmented``).
    """

    states: Any
    solver_objective: float | None = None
    log_potential: float | None = None
    fields: dict[str, Any] = dataclasses.field(default_factory=dict)


@dataclass(kw_only=True)
class RawMapResults:
    """What a method found, before :func:`finish` (mutable, internal).

    The layers between a solver and the caller change it in place (labels,
    the shape of ``states``, the evidence: :meth:`map_states`); only
    :func:`finish` makes the frozen :class:`MapQueryResults`, and it alone
    decides the final termination condition.
    """

    solutions: list[RawSolution] = dataclasses.field(default_factory=list)
    solve_time: float | None = None
    termination_condition: TerminationCondition = TerminationCondition.optimal
    termination_message: str | None = None
    num_requested: int | None = None
    results_class: type[MapQueryResults] = MapQueryResults
    solution_class: type[MapSolution] = MapSolution
    fields: dict[str, Any] = dataclasses.field(default_factory=dict)

    @classmethod
    def none(
        cls,
        solve_time: float | None,
        termination_condition: TerminationCondition = (
            TerminationCondition.infeasible_or_zero_probability
        ),
        termination_message: str | None = None,
        **kwargs: Any,
    ) -> "RawMapResults":
        """No solution, with a termination condition that says why."""
        return cls(
            solve_time=solve_time,
            termination_condition=termination_condition,
            termination_message=termination_message,
            **kwargs,
        )

    def map_states(self, states: Callable[[RawSolution], Any]) -> "RawMapResults":
        """Set each solution's ``states`` to ``states(solution)``; returns ``self``."""
        for soln in self.solutions:
            soln.states = states(soln)
        return self


Scorer = Callable[[RawSolution], float | None]


def finish(raw: RawMapResults, log_potential: Scorer | None = None) -> MapQueryResults:
    """The :class:`MapQueryResults` of ``raw``: the one place results are made.

    ``log_potential(solution)`` scores each solution (``None`` keeps the
    method's own score, if any).  Solutions of probability zero
    (``log_potential == -inf``) are dropped: if the method had found
    everything asked for (``optimal``) or all there is
    (``insufficient_solutions``), the termination condition becomes
    ``zero_probability`` with no solution left (the method found allowed
    assignments, all of probability zero) and ``insufficient_solutions``
    with some left.  A limit is kept: the dropped solutions say nothing about
    those not found.
    """
    if log_potential is not None:
        for soln in raw.solutions:
            soln.log_potential = log_potential(soln)
    kept = [s for s in raw.solutions if s.log_potential != -math.inf]
    dropped = len(raw.solutions) - len(kept)
    tc, message = raw.termination_condition, raw.termination_message
    num_requested = raw.num_requested
    if dropped and tc in (_TC.optimal, _TC.insufficient_solutions):
        if num_requested is None and tc == _TC.optimal:
            num_requested = len(raw.solutions)
        if kept:
            tc = _TC.insufficient_solutions
            message = (
                f"Found {len(raw.solutions)} solutions, but {dropped} have "
                f"probability zero and were dropped; {len(kept)} remain."
            )
        else:
            tc = _TC.zero_probability
            message = (
                "The solver's best assignment has probability zero, so every "
                "allowed assignment does."
            )
    return raw.results_class.of(
        [
            raw.solution_class(
                states=s.states,
                log_potential=s.log_potential,
                solver_objective=s.solver_objective,
                **s.fields,
            )
            for s in kept
        ],
        solve_time=raw.solve_time,
        termination_condition=tc,
        termination_message=message,
        num_requested=num_requested,
        **raw.fields,
    )


def model_scorer(
    model: Any, *, evidence: Mapping[Any, Any] | None, nodes: Sequence[Any]
) -> Scorer:
    """Score a solution of an MN, BN or DBN query.

    The assignment is the solution's ``states`` plus ``evidence``, restricted
    to ``nodes`` (the nodes of the model, unrolled for a DBN).  A solution
    that does not cover ``nodes`` gets ``None``.
    """

    def score(soln: RawSolution) -> float | None:
        assignment = dict(evidence or {})
        assignment.update(soln.states)
        if not all(node in assignment for node in nodes):
            return None
        return log_potential(model, {node: assignment[node] for node in nodes})

    return score


def order_states(raw: RawMapResults, nodes: Sequence[Any]) -> RawMapResults:
    """Put the ``states`` of every solution in the order of ``nodes``.

    So that every method returns the states of an MN, BN or DBN in the same
    order; nodes not in ``nodes`` come last.  Returns ``raw``.
    """
    order = {node: i for i, node in enumerate(nodes)}
    return raw.map_states(
        lambda s: dict(
            sorted(s.states.items(), key=lambda kv: order.get(kv[0], len(order)))
        )
    )


def hmm_scorer(
    hmm: HiddenMarkovModel, observed: Sequence[Any] | dict[int, Any]
) -> Scorer:
    """Score a solution of an HMM query (``log P(hidden, observed)``).

    ``observed`` is the list of observations (the solutions cover the times
    ``0..len(states) - 1``), or a ``{time: label}`` dict of the observed
    times (the sparse observations of the MVR Viterbi, where an unobserved
    time contributes its transition only).
    """

    def score(soln: RawSolution) -> float:
        hidden = as_sequence(soln.states, "hidden states")
        if isinstance(observed, dict):
            obs = observed
        else:
            obs = dict(enumerate(observed[: len(hidden)]))
        return hmm_path_log_potential(hmm, hidden, obs)

    return score

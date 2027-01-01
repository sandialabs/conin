"""The steps that full and marginal MAP queries share.

:func:`run_query` runs a query of
:func:`~conin.algorithms.map.full_map.fmap_query` or
:func:`~conin.algorithms.map.marginal_map.mmap_query`, once its method and
options are checked; the other functions are its steps.
"""

from collections.abc import Callable, Collection, Sequence
from typing import Any

import munch

from conin.algorithms.map.results import MapQueryResults
from conin.constrained_models import ConstrainedGraphicalModel
from conin.exceptions import InvalidInputError
from conin.graphical_models import (
    DiscreteBayesianNetwork,
    DynamicDiscreteBayesianNetwork,
    GraphicalModel,
    HiddenMarkovModel,
)
from conin.graphical_models.assignments import as_sequence
from conin.graphical_models.dynamic_bayesian_network import check_unroll_start
from conin.options import (
    Context,
    Options,
    finish as finish_options,
    start as start_options,
)
from conin.representations.methods import representation_kind
from conin.representations.unrolled import DEFAULT_DBN_STOP, dbn_time_range, last_time
from conin.util.progress import QUIET, Progress, plural


def map_query_args(
    *,
    model: Any = None,
    variables: Collection[Any] | None = None,
    evidence: Any = None,
    observed: list[Any] | None = None,
    start: int = 0,
    stop: int | None = None,
    options: Any = None,
    progress: Progress = QUIET,
) -> munch.Munch:
    """The query that :func:`run_query` passes to the solvers.

    ``model`` is the queried model without its constraints (the solutions are
    scored on it).  ``variables`` are the query variables of a marginal MAP
    query (``None`` for a full one).  ``evidence`` is the evidence as given; for an HMM,
    ``observed`` is the list of observations.  ``options`` are the method
    options (:mod:`conin.options`), and ``progress`` prints the steps
    (:class:`~conin.util.progress.Progress`, set by the ``progress`` option).
    """
    return munch.Munch(
        model=model,
        variables=variables,
        evidence=evidence,
        observed=observed,
        start=start,
        stop=stop,
        options=options,
        progress=progress,
    )


def _context(cmodel: ConstrainedGraphicalModel) -> Context:
    """The facts about the query that decide which options apply."""
    model = cmodel.model
    if isinstance(model, HiddenMarkovModel):
        kind = "hmm"
    elif isinstance(model, DynamicDiscreteBayesianNetwork):
        kind = "dbn"
    elif isinstance(model, DiscreteBayesianNetwork):
        kind = "bn"
    else:
        kind = "mn"
    return Context(model=kind, constrained=bool(cmodel.constraints))


def _representation_kind(
    method: str, cmodel: ConstrainedGraphicalModel, options: Options
) -> str:
    """Return the representation kind that ``method`` solves on ``cmodel``.

    See :mod:`conin.representations.methods`: ``"integer_program"`` pops
    ``ip_formulation`` from ``options`` (``None``/``"markov_network"`` ->
    ``"pyomo"``, ``"strictly_feasible"`` -> ``"pyomo_strictly_feasible"``,
    ``"network_flow"`` -> ``"pyomo_network_flow"``), and
    ``"a_star"`` uses ``"recursive"`` for recursive constraints and
    ``"oracle"`` otherwise.

    Raises
    ------
    InvalidInputError
        For an unknown ``ip_formulation``.
    """
    return representation_kind(method, cmodel, options)


def _structure_params(
    kind: str,
    cmodel: ConstrainedGraphicalModel,
    *,
    start: int,
    stop: int | None,
    nodes: list[Any],
) -> dict[str, Any]:
    """The structure parameters of the ``kind`` representation for this query.

    DBNs are unrolled over ``start..stop``.  ``stop=None`` means the latest
    time of the ``nodes`` the query names (its evidence and variables), and
    at least ``1``, the default of the DBN representations.  HMMs are
    unrolled over ``start..stop`` (``stop`` is already set: see
    :func:`_hmm_time_range`).  The other kinds have no structure parameters
    here.
    """
    if kind not in (
        "pyomo",
        "pyomo_strictly_feasible",
        "pyomo_mmap_minlp",
        "toulbar2",
        "variable_elimination",
    ):
        return {}
    if isinstance(cmodel.model, DynamicDiscreteBayesianNetwork):
        if stop is None:
            last = last_time(nodes)
            stop = None if last is None else max(last, DEFAULT_DBN_STOP)
        start, stop = dbn_time_range(start, stop)
        return dict(start=start, stop=stop)
    if isinstance(cmodel.model, HiddenMarkovModel):
        return dict(start=start, stop=stop)
    return {}


def _observed_time_range(
    observed: Sequence[Any], start: int, stop: int | None
) -> tuple[int, int]:
    """The times ``(start, stop)`` of a query on the observations ``observed`` (a list).

    ``stop`` defaults to the last observation, ``len(observed) - 1``.

    Raises
    ------
    InvalidInputError
        If ``stop`` is past the last observation.
    """
    last = len(observed) - 1
    if stop is None:
        return start, last
    if stop > last:
        raise InvalidInputError(
            f"stop={stop} is past the last observation (time {last})"
        )
    return start, stop


def _hmm_observations(method: str, evidence: Any) -> list[Any] | None:
    """Check the observations of an HMM query; return them as a list.

    The observations are a list or tuple, or a dict keyed by the times
    ``0..T-1``.  ``mvr_viterbi`` takes any ``{time: label}`` dict as sparse
    observations (it returns ``None`` for a dict: the MVR Viterbi reads the
    evidence itself).

    Raises
    ------
    InvalidInputError
        For any other evidence.
    """
    if method == "mvr_viterbi" and isinstance(evidence, dict):
        return None
    what = f"evidence (the observations) of map_query(method={method!r}) on an HMM"
    return as_sequence(evidence, what)


def _hmm_time_range(
    observed: list[Any] | None, start: int, stop: int | None
) -> tuple[int, int | None, list[Any] | None]:
    """The times ``(start, stop)`` and the observations of an HMM query.

    Every HMM method infers over ``start..stop``: ``stop`` defaults to the
    last observation, and the observations after ``stop`` are dropped.
    ``observed`` is ``None`` for the sparse observations of ``mvr_viterbi``,
    whose ``stop`` may also be after the last observation.

    Raises
    ------
    InvalidInputError
        If ``stop`` is past the last (list) observation.
    """
    if observed is None:
        return start, stop, None
    start, stop = _observed_time_range(observed, start, stop)
    return start, stop, observed[: stop + 1]


def run_query(
    pgm: GraphicalModel | ConstrainedGraphicalModel,
    *,
    solve: Callable[[Any, munch.Munch], MapQueryResults],
    method: str,
    variables: Collection[Any] | None = None,
    evidence: Any,
    start: int,
    stop: int | None,
    options: Options,
    what: str,
) -> MapQueryResults:
    """Build the representation of ``method`` and solve the query on it.

    ``solve(repn, query)`` solves the query (:func:`map_query_args`) on the
    representation, ``options`` are the parsed options of ``method`` and
    ``what`` names the query in the messages.
    """
    cmodel = ConstrainedGraphicalModel.ensure(pgm)
    start_options(options, _context(cmodel), what)
    observed = None
    if isinstance(cmodel.model, (DynamicDiscreteBayesianNetwork, HiddenMarkovModel)):
        check_unroll_start(start)
    if isinstance(cmodel.model, HiddenMarkovModel):
        observed = _hmm_observations(method, evidence)
        start, stop, observed = _hmm_time_range(observed, start, stop)
    kind = _representation_kind(method, cmodel, options)
    repn = cmodel.representation(
        kind,
        **_structure_params(
            kind,
            cmodel,
            start=start,
            stop=stop,
            nodes=[
                *(evidence if isinstance(evidence, dict) else ()),
                *(variables or ()),
            ],
        ),
    )
    progress = Progress(
        options.progress if "progress" in type(options).model_fields else False
    )
    progress(f"{what} on the {kind!r} representation")
    query = map_query_args(
        model=cmodel.model,
        variables=variables,
        evidence=evidence,
        observed=observed,
        start=start,
        stop=stop,
        options=options,
        progress=progress,
    )
    results = solve(repn, query)
    finish_options(options, what)
    progress(
        f"Done: {results.termination_condition}, "
        f"{plural(len(results.solutions), 'solution')}"
    )
    return results

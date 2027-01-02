"""The steps that full and marginal MAP queries share.

:func:`run_query` runs a query of
:func:`~conin.algorithms.map.full_map.fmap_query` or
:func:`~conin.algorithms.map.marginal_map.mmap_query`, once its method and
options are checked; the other functions are its steps.
"""

import numbers
from collections.abc import Callable, Collection, Mapping, Sequence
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
from conin.representations.query import MAPQueryData
from conin.representations.unrolled import DEFAULT_DBN_STOP, dbn_time_range, last_time
from conin.util.progress import QUIET, Progress, plural


def map_query_args(
    *,
    model: Any = None,
    query: MAPQueryData | None = None,
    observed: list[Any] | None = None,
    keyed_by_time: bool = False,
    start: int = 0,
    stop: int | None = None,
    options: Any = None,
    progress: Progress = QUIET,
) -> munch.Munch:
    """The query that :func:`run_query` passes to the solvers.

    ``model`` is the queried model without its constraints (the solutions are
    scored on it).  ``query`` is the checked :class:`~conin.representations.MAPQueryData`: the evidence,
    the query variables (every node that is not evidence for a full MAP
    query) and the nuisance variables, on the nodes of the (unrolled) model;
    for an HMM, the evidence is ``{("E", t): label}`` and the nodes are
    ``("H", t)`` and ``("E", t)`` for ``t`` in ``start..stop``.  For an HMM,
    ``observed`` is the list of observations at the times ``start..stop``
    (``None`` for the sparse observations of ``mvr_viterbi``), and
    ``keyed_by_time`` says if the hidden states of the solutions are a dict
    keyed by time (the evidence was a dict) instead of a list.  ``options``
    are the method options (:mod:`conin.options`), and ``progress`` prints
    the steps (:class:`~conin.util.progress.Progress`, set by the
    ``progress`` option).
    """
    return munch.Munch(
        model=model,
        query=MAPQueryData() if query is None else query,
        observed=observed,
        keyed_by_time=keyed_by_time,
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
    kind: str, cmodel: ConstrainedGraphicalModel, *, start: int, stop: int | None
) -> dict[str, Any]:
    """The structure parameters of the ``kind`` representation for this query.

    DBNs and HMMs are unrolled over ``start..stop`` (set by
    :func:`_time_range`).  The other kinds have no structure parameters here.
    """
    if kind not in (
        "pyomo",
        "pyomo_strictly_feasible",
        "pyomo_mmap_minlp",
        "toulbar2",
        "variable_elimination",
    ):
        return {}
    if isinstance(cmodel.model, (DynamicDiscreteBayesianNetwork, HiddenMarkovModel)):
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
    observed: list[Any] | None, start: int, stop: int | None, evidence: Any = None
) -> tuple[int, int, list[Any] | None]:
    """The times ``(start, stop)`` and the observations of an HMM query.

    Every HMM method infers over ``start..stop``: ``stop`` defaults to the
    last observation, and the observations after ``stop`` are dropped.
    ``observed`` is ``None`` for the sparse observations ``evidence`` (a
    ``{time: label}`` dict) of ``mvr_viterbi``: ``stop`` defaults to the last
    of their times, and may also be after it.

    Raises
    ------
    InvalidInputError
        If ``stop`` is past the last (list) observation, or if there are
        neither sparse observations nor ``stop``.
    """
    if observed is not None:
        start, stop = _observed_time_range(observed, start, stop)
        return start, stop, observed[: stop + 1]
    if stop is None:
        times = [t for t in evidence or () if isinstance(t, numbers.Integral)]
        if not times:
            raise InvalidInputError(
                "mvr_viterbi needs a stop time or at least one observation"
            )
        stop = int(max(times))
    return start, stop, None


def _time_range(
    cmodel: ConstrainedGraphicalModel,
    method: str,
    *,
    variables: Collection[Any],
    evidence: Any,
    start: int,
    stop: int | None,
) -> tuple[int, int | None, list[Any] | None]:
    """The times ``(start, stop)`` of a query, and the observations of an HMM.

    A DBN is unrolled over ``start..stop``; ``stop=None`` means the latest
    time of the nodes the query names (its evidence and variables), and at
    least ``1``.  For an HMM, see :func:`_hmm_time_range`.  Static models
    have no times (``stop`` is returned as given).

    Raises
    ------
    InvalidInputError
        If ``start`` is not ``0`` for a DBN or an HMM, or for the times of
        :func:`_hmm_time_range`.
    """
    model = cmodel.model
    if isinstance(model, HiddenMarkovModel):
        check_unroll_start(start)
        observed = _hmm_observations(method, evidence)
        return _hmm_time_range(observed, start, stop, evidence)
    if isinstance(model, DynamicDiscreteBayesianNetwork):
        check_unroll_start(start)
        if stop is None:
            nodes = [*(evidence if isinstance(evidence, dict) else ()), *variables]
            last = last_time(nodes)
            stop = None if last is None else max(last, DEFAULT_DBN_STOP)
        start, stop = dbn_time_range(start, stop)
    return start, stop, None


def _node_states(model: Any, start: int, stop: int | None) -> dict[Any, list[Any]]:
    """``{node: states}`` for the nodes of the query, unrolled over ``start..stop``.

    For a DBN, its static nodes and the dynamic nodes ``(name, t)``; for an
    HMM, the hidden nodes ``("H", t)`` and the observed nodes ``("E", t)``.
    """
    if isinstance(model, HiddenMarkovModel):
        assert stop is not None
        states: dict[Any, list[Any]] = {}
        for t in range(start, stop + 1):
            states["H", t] = list(model.hidden_states)
            states["E", t] = list(model.observable_states)
        return states
    if isinstance(model, DynamicDiscreteBayesianNetwork):
        assert stop is not None
        states = dict(model.states)
        for t in range(start, stop + 1):
            for name, values in model.dynamic_states.items():
                states[name, t] = values
        return states
    return dict(model.states)


def _hmm_evidence(
    observed: list[Any] | None, evidence: Any, start: int, stop: int | None
) -> dict[Any, Any]:
    """The observations as the evidence ``{("E", t): label}`` at the times ``start..stop``.

    The observations of a list after ``stop`` are dropped.  The sparse
    observations of ``mvr_viterbi`` (``observed`` is ``None``) must be at
    those times.

    Raises
    ------
    InvalidInputError
        For a sparse observation at a time outside ``start..stop``.
    """
    assert stop is not None
    if observed is not None:
        return {("E", t): observed[t] for t in range(start, stop + 1)}
    for t in evidence:
        if isinstance(t, numbers.Integral) and not start <= int(t) <= stop:
            raise InvalidInputError(
                f"Observation time {t} is outside the horizon [{start}, {stop + 1})."
            )
    return {("E", t): label for t, label in evidence.items()}


def query_data(
    states: Mapping[Any, Sequence[Any]],
    *,
    evidence: Mapping[Any, Any],
    variables: Collection[Any] | None,
) -> MAPQueryData:
    """Check the ``evidence`` and the query ``variables``; return the :class:`~conin.representations.MAPQueryData`.

    ``states`` are the states of the nodes of the (unrolled) model.
    ``variables=None`` means every node that is not evidence (a full MAP
    query).

    Raises
    ------
    InvalidInputError
        For an evidence node or a query variable that is not a node, a state
        that is not one of the node's, or a query variable that is also
        evidence.
    """
    for node, state in evidence.items():
        if node not in states:
            raise InvalidInputError(f"Unknown evidence variable {node!r}")
        if state not in states[node]:
            raise InvalidInputError(
                f"Unknown state {state!r} of the evidence variable {node!r} "
                f"(its states are {list(states[node])})"
            )
    if variables is not None:
        for node in variables:
            if node not in states:
                raise InvalidInputError(f"Unknown query variable {node!r}")
            if node in evidence:
                raise InvalidInputError(
                    f"The variable {node!r} is both a query variable and evidence"
                )
    return MAPQueryData.of(states, evidence=evidence, variables=variables)


def _check_evidence_type(cmodel: ConstrainedGraphicalModel, evidence: Any) -> None:
    """Raise ``InvalidInputError`` unless the evidence of an MN, BN or DBN is a dict (or ``None``)."""
    if evidence is not None and not isinstance(evidence, Mapping):
        raise InvalidInputError(
            "The evidence of a map_query on a "
            f"{type(cmodel.model).__name__} is a dict {{node: state}}, "
            f"not a {type(evidence).__name__}"
        )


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
    """Check the query, build the representation of ``method`` and solve the query on it.

    The evidence and the query ``variables`` (``None`` for a full MAP query)
    are checked against the model, unrolled over ``start..stop`` for a DBN
    or an HMM, and passed to the solver as a :class:`~conin.representations.MAPQueryData`, in which
    every node is evidence, a query variable or a nuisance variable.
    ``solve(repn, query)`` solves the query (:func:`map_query_args`) on the
    representation, ``options`` are the parsed options of ``method`` and
    ``what`` names the query in the messages.

    Raises
    ------
    InvalidInputError
        For evidence or query variables that do not fit the model (see
        :func:`query_data`), evidence of the wrong type, or a time range
        that does not fit it.
    """
    cmodel = ConstrainedGraphicalModel.ensure(pgm)
    start_options(options, _context(cmodel), what)
    is_hmm = isinstance(cmodel.model, HiddenMarkovModel)
    if not is_hmm:
        _check_evidence_type(cmodel, evidence)
    start, stop, observed = _time_range(
        cmodel,
        method,
        variables=variables or (),
        evidence=evidence,
        start=start,
        stop=stop,
    )
    query = query_data(
        _node_states(cmodel.model, start, stop),
        evidence=(
            _hmm_evidence(observed, evidence, start, stop)
            if is_hmm
            else dict(evidence or {})
        ),
        variables=variables,
    )
    kind = _representation_kind(method, cmodel, options)
    repn = cmodel.representation(
        kind, **_structure_params(kind, cmodel, start=start, stop=stop)
    )
    progress = Progress(
        options.progress if "progress" in type(options).model_fields else False
    )
    progress(f"{what} on the {kind!r} representation")
    q = map_query_args(
        model=cmodel.model,
        query=query,
        observed=observed,
        keyed_by_time=is_hmm and (isinstance(evidence, dict) or bool(variables)),
        start=start,
        stop=stop,
        options=options,
        progress=progress,
    )
    results = solve(repn, q)
    finish_options(options, what)
    progress(
        f"Done: {results.termination_condition}, "
        f"{plural(len(results.solutions), 'solution')}"
    )
    return results

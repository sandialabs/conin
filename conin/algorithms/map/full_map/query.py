"""The ``fmap_query`` entry point: full MAP queries.

:func:`~conin.algorithms.map.map_query`, the public function, calls it.

A query goes through four steps:

1. normalise the model: a bare graphical model is wrapped as
   ``ConstrainedGraphicalModel(model)`` (no constraints), so every query runs on a
   constrained model;
2. pick the representation kind from ``method`` (and, for
   ``"integer_program"``, ``ip_formulation``; for ``"a_star"``, the
   constraint family);
3. build that representation with its structure parameters
   (``cmodel.representation(kind, **params)``);
4. solve the query with the overload of :func:`_solve_map_query` for the
   representation's class.

Whether a (model type, constraint family) pair supports a method is decided
by the representation registry: unsupported pairs raise its
``InvalidInputError``.
"""

from collections.abc import Callable, Collection, Sequence
from typing import Any

import munch
from ovld import ovld

from conin.constrained_models import ConstrainedGraphicalModel
from conin.exceptions import InvalidInputError
import conin.config
from conin.graphical_models import (
    DiscreteBayesianNetwork,
    DynamicDiscreteBayesianNetwork,
    GraphicalModel,
    HiddenMarkovModel,
)
from conin.graphical_models.assignments import as_sequence
from conin.graphical_models.dynamic_bayesian_network import check_unroll_start
from conin.representations.matvec import MatVecHMMRepresentation
from conin.representations.mvr import MVRHMMRepresentation
from conin.representations.oracle import OracleHMMRepresentation
from conin.representations.pyomo import (
    PyomoFactorRepresentation,
    PyomoHMMRepresentation,
    PyomoNetworkFlowHMMRepresentation,
    PyomoStrictlyFeasibleFactorRepresentation,
    PyomoStrictlyFeasibleHMMRepresentation,
)
from conin.representations.recursive import RecursiveHMMRepresentation
from conin.representations.toulbar2 import (
    Toulbar2FactorRepresentation,
    Toulbar2HMMRepresentation,
)
from conin.representations.unrolled import DEFAULT_DBN_STOP, dbn_time_range, last_time
from conin.representations.variable_elimination import (
    VariableEliminationHMMRepresentation,
    VariableEliminationRepresentation,
)

from conin.algorithms.map.results import (
    MapQueryResults,
    RawMapResults,
    finish,
    hmm_scorer,
    model_scorer,
    order_states,
)
from conin.algorithms.map.variable_elimination.solve import (
    _solve_variable_elimination,
)
from conin.representations.methods import (
    MAP_METHODS,
    check_method,
    representation_kind,
)
from conin.util.progress import Progress, plural
from conin.options import (
    Context,
    Options,
    finish as finish_options,
    parse,
    start as start_options,
    with_default,
)
from .hmm_results import key_solutions_by_time, solve_unrolled_hmm
from .oracle.a_star_hmm import _a_star
from .pyomo.hmm_network_flow import _solve_network_flow
from .pyomo.solve import _solve_pyomo
from .query_checks import map_query_args
from .recursive.a_star_hmm import _recursive_a_star
from .toulbar2.solve import _solve_toulbar2
from .unconstrained.viterbi_hmm import _viterbi

METHODS = MAP_METHODS
"""The ``method`` values of :func:`fmap_query`."""

# ---------------------------------------------------------------------
# Steps 1-3: normalise, pick the representation kind, build it
# ---------------------------------------------------------------------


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


def fmap_query(
    pgm: GraphicalModel | ConstrainedGraphicalModel,
    *,
    method: str,
    variables: Collection[Any] | None = None,
    evidence: Any = None,
    start: int = 0,
    stop: int | None = None,
    options: Options | None = None,
    **option_keywords: Any,
) -> MapQueryResults:
    """Compute a full MAP assignment: the MAP query behind :func:`~conin.algorithms.map.map_query`.

    The parameters, results and errors are those of
    :func:`~conin.algorithms.map.map_query`, the public entry point, which
    documents them.  The error messages and the progress output name
    ``map_query``, the function that users call.
    """
    check_method(method, METHODS, "inference type")
    what = f"map_query(method={method!r})"
    opts = parse("map", method, options, option_keywords, what)
    if method == "integer_program" and opts._peek("solver") is None:
        # The conditions depend on the solver that runs (e.g. gurobi for
        # cuts).  Without any MIP solver, the solve raises later, after the
        # checks of the model and evidence.
        found = conin.config.default_mip_solver
        if found is not None:
            opts = with_default(opts, what, solver=found)
    cmodel = ConstrainedGraphicalModel.ensure(pgm)
    start_options(opts, _context(cmodel), what)
    observed = None
    if isinstance(cmodel.model, (DynamicDiscreteBayesianNetwork, HiddenMarkovModel)):
        check_unroll_start(start)
    if isinstance(cmodel.model, HiddenMarkovModel):
        observed = _hmm_observations(method, evidence)
        start, stop, observed = _hmm_time_range(observed, start, stop)
    kind = _representation_kind(method, cmodel, opts)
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
        opts.progress if "progress" in type(opts).model_fields else False
    )
    progress(f"map_query(method={method!r}) on the {kind!r} representation")
    query = map_query_args(
        model=cmodel.model,
        variables=variables,
        evidence=evidence,
        observed=observed,
        start=start,
        stop=stop,
        options=opts,
        progress=progress,
    )
    results = _solve_map_query(repn, query)
    finish_options(opts, what)
    progress(
        f"Done: {results.termination_condition}, "
        f"{plural(len(results.solutions), 'solution')}"
    )
    return results


# ---------------------------------------------------------------------
# Step 4: one overload per backend, and one per HMM algorithm
# ---------------------------------------------------------------------
#
# The factor backends (Pyomo, toulbar2, variable elimination) have one solver each, for the
# MN, BN and DBN representations (overloads on the backend's base class).
# Their HMM representations are solved as the unrolled DBN by
# solve_unrolled_hmm.  Network flow, Viterbi, A* and the MVR Viterbi are
# HMM algorithms with their own overloads.  The solvers return a
# RawMapResults; each overload makes the MapQueryResults once, with finish()
# (conin.algorithms.map.results), which scores the solutions on the model.


def _factor_solve(
    solve: Callable[[Any, munch.Munch], RawMapResults], repn: Any, q: munch.Munch
) -> MapQueryResults:
    """Solve an MN, BN or DBN query; score the solutions on the (unrolled) model."""
    raw = order_states(solve(repn, q), repn.nodes)
    return finish(raw, model_scorer(repn.pgm, evidence=q.evidence, nodes=repn.nodes))


def _unrolled_hmm_solve(
    solve: Callable[[Any, munch.Munch], RawMapResults],
    method: str,
    repn: Any,
    q: munch.Munch,
) -> MapQueryResults:
    """Solve an HMM query as its unrolled DBN; score the solutions on the HMM.

    (``solution_with_evidence`` does not apply to an HMM: the solutions hold
    only the hidden states.)
    """
    raw = solve_unrolled_hmm(solve, repn, q)
    return finish(raw, hmm_scorer(q.model, q.observed))


@ovld
def _solve_map_query(repn: PyomoFactorRepresentation, q):
    return _factor_solve(_solve_pyomo, repn, q)


@ovld
def _solve_map_query(repn: PyomoHMMRepresentation, q):
    return _unrolled_hmm_solve(_solve_pyomo, "integer_program", repn, q)


@ovld
def _solve_map_query(repn: PyomoStrictlyFeasibleFactorRepresentation, q):
    return _factor_solve(_solve_pyomo, repn, q)


@ovld
def _solve_map_query(repn: PyomoStrictlyFeasibleHMMRepresentation, q):
    return _unrolled_hmm_solve(_solve_pyomo, "integer_program", repn, q)


@ovld
def _solve_map_query(repn: PyomoNetworkFlowHMMRepresentation, q):
    raw = _solve_network_flow(repn, q)
    return finish(raw, hmm_scorer(repn.hidden_markov_model, q.observed))


@ovld
def _solve_map_query(repn: Toulbar2FactorRepresentation, q):
    return _factor_solve(_solve_toulbar2, repn, q)


@ovld
def _solve_map_query(repn: Toulbar2HMMRepresentation, q):
    return _unrolled_hmm_solve(_solve_toulbar2, "toulbar2", repn, q)


@ovld
def _solve_map_query(repn: VariableEliminationRepresentation, q):
    return _factor_solve(_solve_variable_elimination, repn, q)


@ovld
def _solve_map_query(repn: VariableEliminationHMMRepresentation, q):
    return _unrolled_hmm_solve(
        _solve_variable_elimination, "variable_elimination", repn, q
    )


def _hmm_search(
    search: Callable[..., RawMapResults], repn: Any, q: munch.Munch, **options: Any
) -> MapQueryResults:
    """Run an HMM search on the observations; key the solutions by time for dict evidence."""
    raw = search(repn, observed=q.observed, **options)
    if isinstance(q.evidence, dict):
        key_solutions_by_time(raw)
    return finish(raw, hmm_scorer(repn.model, q.observed))


@ovld
def _solve_map_query(repn: MatVecHMMRepresentation, q):
    return _hmm_search(_viterbi, repn, q)


@ovld
def _solve_map_query(repn: OracleHMMRepresentation, q):
    return _hmm_search(_a_star, repn, q, **_a_star_options(q))


@ovld
def _solve_map_query(repn: RecursiveHMMRepresentation, q):
    return _hmm_search(_recursive_a_star, repn, q, **_a_star_options(q))


def _a_star_options(q: munch.Munch) -> dict[str, Any]:
    """The keyword arguments of both A* searches."""
    o = q.options
    return dict(
        num_solutions=o.num_solutions,
        max_iterations=o.max_iterations,
        max_time=o.max_time,
        max_prefixes=o.max_prefixes,
        progress=q.progress,
    )


@ovld
def _solve_map_query(repn: MVRHMMRepresentation, q):
    # List observations are already cut at stop (q.observed); a dict is sparse.
    evidence = q.evidence if q.observed is None else q.observed
    if q.stop is not None:
        time_horizon = q.stop + 1
    elif isinstance(evidence, dict):
        if not evidence:
            raise InvalidInputError(
                "mvr_viterbi needs a stop time or at least one observation"
            )
        time_horizon = max(evidence) + 1
    else:
        time_horizon = None
    # Imported here so that importing conin does not import torch.
    from conin.algorithms.map.full_map.mvr.viterbi import _mvr_viterbi

    raw = _mvr_viterbi(
        repn,
        evidence,
        time_horizon=time_horizon,
        return_augmented=True,
        device=q.options.device,
        **({} if q.options.dtype is None else dict(dtype=q.options.dtype)),
    )
    if isinstance(evidence, dict):
        raw.map_states(lambda s: dict(enumerate(s.states)))
    # The observations may be sparse ({time: label}); an unobserved time
    # contributes its transition only, as in the MVR Viterbi's own score.
    return finish(raw, hmm_scorer(repn.model, evidence))

"""The ``fmap_query`` entry point.

A query goes through four steps:

1. normalise the model: a bare graphical model is wrapped as
   ``ConstrainedGraphicalModel(model)`` (no constraints), so every query runs on a
   constrained model;
2. pick the representation kind from ``method`` (and, for
   ``"integer_program"``, ``ip_formulation``; for ``"a_star"``, the
   constraint family);
3. build that representation with its structure parameters
   (``cmodel.representation(kind, **params)``);
4. solve the query with the overload of :func:`_solve_fmap_query` for the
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

from .hmm_results import key_solutions_by_time, solve_unrolled_hmm
from .results import (
    MapQueryResults,
    RawMapResults,
    finish,
    hmm_scorer,
    model_scorer,
    order_states,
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
from .oracle.a_star_hmm import _a_star
from .pyomo.hmm_network_flow import _solve_network_flow
from .pyomo.solve import _solve_pyomo
from .query_checks import fmap_query_args
from .recursive.a_star_hmm import _recursive_a_star
from .toulbar2.solve import _solve_toulbar2
from .unconstrained.viterbi_hmm import _viterbi
from .variable_elimination.solve import _solve_variable_elimination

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
    what = f"evidence (the observations) of fmap_query(method={method!r}) on an HMM"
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
    """Compute a MAP assignment

    The model is normalised to a constrained model (a bare model is used with
    no constraints), ``method`` selects a representation of it (see the table
    below), and the query is solved on that representation.

    ======================== =========================================== =======================
    ``method``               representation kind                         models
    ======================== =========================================== =======================
    ``integer_program``      ``"pyomo"``; ``"pyomo_strictly_feasible"``  MN, BN, DBN, HMM
                             with ``ip_formulation=                      (network flow: HMM)
                             "strictly_feasible"``; or
                             ``"pyomo_network_flow"`` with
                             ``ip_formulation="network_flow"``
    ``toulbar2``             ``"toulbar2"``                              MN, BN, DBN, HMM
    ``variable_elimination`` ``"variable_elimination"``                  MN, BN, DBN, HMM
    ``a_star``               ``"oracle"``, or ``"recursive"`` for        HMM
                             recursive constraints
    ``viterbi``              ``"matvec"`` (no constraints)               HMM
    ``mvr_viterbi``          ``"mvr"`` (needs torch)                     HMM
    ======================== =========================================== =======================

    Parameters
    ----------
    pgm : Graphical model to solve.
        A CONIN model or constrained model.  Convert a pgmpy model with
        :func:`conin.util.pgmpy.convert_pgmpy_to_conin` first.
    method : string
        The string name of the inference method.
    variables : list, optional
        Variables included in the MAP query. Support for partial MAP queries
        depends on the selected method: ``variable_elimination`` supports
        them; the other methods raise ``NotImplementedError`` unless
        ``variables`` names every node.
    evidence : dict or list, optional
        Observed variable assignments. For static models, a dictionary of
        ``{variable: state}``. For dynamic Bayesian networks, a dictionary
        keyed by ``(variable, time)``. For hidden Markov models, the
        observations (required): a list or tuple, or a dictionary keyed by
        the times ``0..T-1`` (the hidden states are then returned keyed by
        time index); ``mvr_viterbi`` also accepts a sparse ``{time: label}``
        dictionary.
    start : int, optional
        Initial time index for dynamic models (ignored by static models).
        Only ``0`` is supported: any other value raises
        ``InvalidInputError``.
    stop : int, optional
        Final time index for dynamic models (ignored by static models).
        For DBNs it defaults to the latest time in ``evidence`` and
        ``variables``, and at least ``1``.  For HMMs, every method infers over
        ``start..stop`` and ignores the observations after ``stop``, which
        defaults to the last observation (a later ``stop`` raises
        ``InvalidInputError``).  With sparse ``{time: label}`` observations,
        ``mvr_viterbi`` infers over ``0..stop``, where ``stop`` defaults to
        the last observed time and may be after it.
    options : conin.options.Options, optional
        The method options as one object (see below); not with keywords.
    **option_keywords
        The method options (``solver="glpk"``, ...), listed per method with
        when each applies in the "Method options" section of the inference
        API docs (:mod:`conin.options`).  An unknown option raises
        ``TypeError``; an option that does not apply to this query (e.g.
        ``solution_with_evidence`` on an HMM, whose solutions hold only the
        hidden states) raises ``InvalidInputError``.  ``ip_formulation``
        (``"markov_network"``, the default, ``"strictly_feasible"`` or
        ``"network_flow"``) selects the integer program; ``"strictly_feasible"``
        keeps the factor configurations of probability zero, at a large
        penalty, so that it is feasible whenever the constraints and evidence
        are, and tells ``"infeasible"`` from ``"zero_probability"``.

        Two options say what the query prints (both ``False`` by default):
        ``solver_output=True`` shows the log of the outside solver that CONIN
        calls (the MIP solver for ``integer_program``, toulbar2 for
        ``toulbar2``), as that solver writes it; ``progress=True`` prints
        CONIN's own steps, one line each with the seconds since the query
        started: building the model and its size, solving, the termination
        condition, and for ``a_star`` the search state every 100 iterations.
        ``progress`` is taken by every method except ``viterbi`` and
        ``mvr_viterbi``, which print nothing.

    Returns
    -------
    MapQueryResults
        The same for every method (see :mod:`conin.algorithms.full_map.results`):
        ``solution`` (the best solution), ``solutions`` (a tuple, best first),
        ``status`` (``"ok"``, ``"warning"``, ``"aborted"`` or ``"error"``),
        ``termination_condition`` (``"optimal"`` or why the query stopped),
        ``termination_message`` (the details, for a person) and
        ``solve_time``.  If the evidence or the constraints exclude every
        assignment (or leave only assignments of probability zero),
        ``solution`` is ``None``, ``solutions`` is empty and
        ``termination_condition`` is ``"infeasible"``,
        ``"zero_probability"`` or ``"infeasible_or_zero_probability"``
        (:func:`~conin.algorithms.full_map.results.has_no_solution`), for
        every method.
        Each solution has ``states`` (``{node: state}``; for an HMM, the hidden states as a
        list, or a dict keyed by time step if the evidence was a dict),
        ``log_potential`` (:func:`conin.algorithms.scoring.log_potential` of the
        assignment and the evidence on the model without its constraints;
        ``None`` for a partial MAP query) and ``solver_objective`` (the
        integer program's or toulbar2's objective value, in the backend's
        scale; ``None`` for the other methods).  ``mvr_viterbi`` solutions
        also have ``augmented`` (the decoded augmented path).

    Raises
    ------
    InvalidInputError
        For an unknown ``method``, an invalid option value or an option that
        does not apply to the query, if ``method`` does
        not support the model type or its constraint family (no such
        representation is registered), if the evidence of an HMM is not a
        list, tuple or dict keyed by ``0..T-1``, if ``start`` is not ``0``
        for a DBN or HMM, or if ``stop`` is past the last observation.
    TypeError
        If ``pgm`` is not a supported model type, or for an option that the
        method does not take.
    conin.options.OptionsBugError
        If CONIN's code and its option table disagree (a bug in CONIN).
    NotImplementedError
        For a partial MAP query (``variables``) with a method other than
        ``variable_elimination``.
    ImportError
        If the method's backend is not installed (pytoulbar2 for
        ``toulbar2``, torch for ``mvr_viterbi``).

    Examples
    --------
    Static model (Markov network):

    >>> import conin.examples.markov_network
    >>> from conin.algorithms.full_map import fmap_query
    >>> example = conin.examples.markov_network.abc_mn()
    >>> results = fmap_query(example, method="integer_program", solver="glpk")  # doctest: +SKIP

    Dynamic model (Hidden Markov model):

    >>> import conin.examples.hidden_markov_model
    >>> from conin.algorithms.full_map import fmap_query
    >>> pgm = conin.examples.hidden_markov_model.sticky_hmm()
    >>> results = fmap_query(pgm, method="integer_program", evidence=["o0", "o1"], solver="glpk")  # doctest: +SKIP
    """
    check_method(method, METHODS, "inference type")
    what = f"fmap_query(method={method!r})"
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
    progress(f"fmap_query(method={method!r}) on the {kind!r} representation")
    query = fmap_query_args(
        model=cmodel.model,
        variables=variables,
        evidence=evidence,
        observed=observed,
        start=start,
        stop=stop,
        options=opts,
        progress=progress,
    )
    results = _solve_fmap_query(repn, query)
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
# (conin.algorithms.full_map.results), which scores the solutions on the model.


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
def _solve_fmap_query(repn: PyomoFactorRepresentation, q):
    return _factor_solve(_solve_pyomo, repn, q)


@ovld
def _solve_fmap_query(repn: PyomoHMMRepresentation, q):
    return _unrolled_hmm_solve(_solve_pyomo, "integer_program", repn, q)


@ovld
def _solve_fmap_query(repn: PyomoStrictlyFeasibleFactorRepresentation, q):
    return _factor_solve(_solve_pyomo, repn, q)


@ovld
def _solve_fmap_query(repn: PyomoStrictlyFeasibleHMMRepresentation, q):
    return _unrolled_hmm_solve(_solve_pyomo, "integer_program", repn, q)


@ovld
def _solve_fmap_query(repn: PyomoNetworkFlowHMMRepresentation, q):
    raw = _solve_network_flow(repn, q)
    return finish(raw, hmm_scorer(repn.hidden_markov_model, q.observed))


@ovld
def _solve_fmap_query(repn: Toulbar2FactorRepresentation, q):
    return _factor_solve(_solve_toulbar2, repn, q)


@ovld
def _solve_fmap_query(repn: Toulbar2HMMRepresentation, q):
    return _unrolled_hmm_solve(_solve_toulbar2, "toulbar2", repn, q)


@ovld
def _solve_fmap_query(repn: VariableEliminationRepresentation, q):
    return _factor_solve(_solve_variable_elimination, repn, q)


@ovld
def _solve_fmap_query(repn: VariableEliminationHMMRepresentation, q):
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
def _solve_fmap_query(repn: MatVecHMMRepresentation, q):
    return _hmm_search(_viterbi, repn, q)


@ovld
def _solve_fmap_query(repn: OracleHMMRepresentation, q):
    return _hmm_search(_a_star, repn, q, **_a_star_options(q))


@ovld
def _solve_fmap_query(repn: RecursiveHMMRepresentation, q):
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
def _solve_fmap_query(repn: MVRHMMRepresentation, q):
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
    from conin.algorithms.full_map.mvr.viterbi import _mvr_viterbi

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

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

from collections.abc import Callable
from typing import Any

import munch
from ovld import ovld

from conin.constrained_models import ConstrainedGraphicalModel
from conin.exceptions import InvalidInputError
import conin.config
from conin.graphical_models import GraphicalModel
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
from conin.representations.variable_elimination import (
    VariableEliminationHMMRepresentation,
    VariableEliminationRepresentation,
)

from conin.algorithms.map.query_checks import run_query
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
    FULL_MAP_METHODS,
    MARGINAL_MAP_METHODS,
    check_method,
)
from conin.options import Options, parse, with_default
from .hmm_results import key_solutions_by_time, solve_unrolled_hmm
from .oracle.a_star_hmm import _a_star
from .pyomo.hmm_network_flow import _solve_network_flow
from .pyomo.solve import _solve_pyomo
from .recursive.a_star_hmm import _recursive_a_star
from .toulbar2.solve import _solve_toulbar2
from .unconstrained.viterbi_hmm import _viterbi

METHODS = FULL_MAP_METHODS
"""The ``method`` values of :func:`fmap_query`."""


def fmap_query(
    pgm: GraphicalModel | ConstrainedGraphicalModel,
    *,
    method: str,
    evidence: Any = None,
    start: int = 0,
    stop: int | None = None,
    options: Options | None = None,
    **option_keywords: Any,
) -> MapQueryResults:
    """Compute a full MAP assignment: the most likely states of all the variables.

    :func:`~conin.algorithms.map.map_query`, the public entry point, calls it
    when no query variables are given, and documents the parameters, results
    and errors.  (:func:`~conin.algorithms.map.marginal_map.mmap_query` finds
    the states of some variables, with the others summed out.)  The error
    messages and the progress output name ``map_query``, the function that
    users call.
    """
    if method in MARGINAL_MAP_METHODS and method not in METHODS:
        raise NotImplementedError(
            f"method={method!r} only supports marginal MAP queries: pass the query "
            "variables (variables=...)"
        )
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
    return run_query(
        pgm,
        solve=_solve_map_query,
        method=method,
        evidence=evidence,
        start=start,
        stop=stop,
        options=opts,
        what=what,
    )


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

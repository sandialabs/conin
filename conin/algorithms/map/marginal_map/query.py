"""The ``mmap_query`` entry point: marginal MAP queries.

:func:`~conin.algorithms.map.map_query`, the public function, calls it when
query variables are given.  A query goes through the same steps as a full MAP
query (:mod:`conin.algorithms.map.full_map.query`), and is solved with the
overload of :func:`_solve_mmap_query` for the representation's class.
"""

from collections.abc import Callable, Collection
from functools import partial
from typing import Any

import munch
from ovld import ovld

from conin.algorithms.map.query_checks import run_query
from conin.algorithms.map.results import (
    MapQueryResults,
    RawMapResults,
    finish,
    order_states,
)
from conin.algorithms.map.variable_elimination.solve import (
    _solve_variable_elimination,
)
from conin.algorithms.scoring.assignment import hmm_path_log_potential, log_potential
from conin.constrained_models import ConstrainedGraphicalModel
from conin.exceptions import InvalidInputError
from conin.graphical_models import GraphicalModel
from conin.options import Options, parse
from conin.representations.methods import (
    FULL_MAP_METHODS,
    MARGINAL_MAP_METHODS,
    check_method,
)
from conin.representations.pyomo import (
    PyomoHMM_MMAP_MINLP_Representation,
    PyomoMMAPMINLPRepresentation,
)
from conin.representations.unrolled import unrolled_evidence
from conin.representations.variable_elimination import (
    VariableEliminationHMMRepresentation,
    VariableEliminationRepresentation,
)

from .pyomo.solve import _solve_mmap_minlp

METHODS = MARGINAL_MAP_METHODS
"""The ``method`` values of :func:`mmap_query`."""


def mmap_query(
    pgm: GraphicalModel | ConstrainedGraphicalModel,
    *,
    method: str,
    variables: Collection[Any],
    evidence: Any = None,
    start: int = 0,
    stop: int | None = None,
    options: Options | None = None,
    **option_keywords: Any,
) -> MapQueryResults:
    """Compute a marginal MAP assignment: the most likely states of ``variables``.

    The variables in neither ``variables`` nor ``evidence`` are summed out
    (:func:`~conin.algorithms.map.full_map.fmap_query` maximises over them
    instead).  With constraints, only the assignments that satisfy them are
    summed.  The methods are ``"variable_elimination"`` and ``"minlp"``, which
    solves a mixed-integer nonlinear program with Gurobi.

    :func:`~conin.algorithms.map.map_query`, the public entry point, documents
    the parameters, results and errors.  The error messages and the progress
    output name ``map_query``, the function that users call.
    """
    if method in FULL_MAP_METHODS and method not in METHODS:
        raise NotImplementedError(
            "Marginal MAP queries (variables=...) are only supported by "
            f"the methods {', '.join(map(repr, METHODS))}, not by "
            f"method={method!r}; leave out variables for a full MAP query"
        )
    check_method(method, METHODS, "inference type")
    what = f"map_query(method={method!r})"
    variables = list(dict.fromkeys(variables))
    if not variables:
        raise InvalidInputError("A marginal MAP query needs at least one variable")
    return run_query(
        pgm,
        solve=_solve_mmap_query,
        method=method,
        variables=variables,
        evidence=evidence,
        start=start,
        stop=stop,
        options=parse("map", method, options, option_keywords, what),
        what=what,
    )


def _factor_solve(
    solve: Callable[[Any, munch.Munch], RawMapResults], repn: Any, q: munch.Munch
) -> MapQueryResults:
    """Solve an MN, BN or DBN query (``solve`` scores the solution too)."""
    return finish(order_states(solve(repn, q), repn.nodes))


def _unrolled_hmm_solve(
    solve: Callable[[Any, munch.Munch], RawMapResults], repn: Any, q: munch.Munch
) -> MapQueryResults:
    """Solve the query on the unrolled DBN; key the hidden states by time.

    The query variables may be any of the times, so the states are a dict for
    list observations too.
    """
    evidence = unrolled_evidence(q.observed, repn.start, repn.stop)
    raw = solve(repn, munch.Munch(q, evidence=evidence))
    order_states(raw, repn.nodes)
    return finish(
        raw.map_states(lambda s: {t: state for (_, t), state in s.states.items()})
    )


@ovld
def _solve_mmap_query(repn: VariableEliminationRepresentation, q):
    return _factor_solve(_solve_variable_elimination, repn, q)


@ovld
def _solve_mmap_query(repn: VariableEliminationHMMRepresentation, q):
    return _unrolled_hmm_solve(_solve_variable_elimination, repn, q)


@ovld
def _solve_mmap_query(repn: PyomoMMAPMINLPRepresentation, q):
    solve = partial(
        _solve_mmap_minlp, log_potential=lambda states: log_potential(repn.pgm, states)
    )
    return _factor_solve(solve, repn, q)


@ovld
def _solve_mmap_query(repn: PyomoHMM_MMAP_MINLP_Representation, q):
    # Scored on the HMM: repn.pgm is its DBN, which cannot score a single time.
    observed = dict(enumerate(q.observed))

    def score(states: dict[Any, Any]) -> float:
        hidden = [states["H", t] for t in repn.time_steps]
        return hmm_path_log_potential(q.model, hidden, observed)

    return _unrolled_hmm_solve(partial(_solve_mmap_minlp, log_potential=score), repn, q)

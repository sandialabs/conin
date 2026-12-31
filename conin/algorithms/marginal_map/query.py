"""The ``mmap_query`` entry point: marginal MAP queries.

A query goes through the same steps as ``fmap_query``
(:mod:`conin.algorithms.full_map.query`):

1. normalise the model (a bare model is wrapped with no constraints);
2. pick the representation kind from ``method`` (the table is shared with
   ``fmap_query``, :mod:`conin.representations.methods`);
3. build that representation with its structure parameters (DBNs and HMMs
   are unrolled over ``start..stop``);
4. solve the query with the overload of :func:`_solve_mmap_query` for the
   representation's class.

Unsupported (model type, constraint family) pairs raise the representation
registry's ``InvalidInputError``.
"""

from collections.abc import Collection
from typing import Any

import munch
from ovld import ovld

from conin.algorithms.full_map.query import (
    _context,
    _observed_time_range,
    _structure_params,
)
from conin.algorithms.full_map.query_checks import fmap_query_args
from conin.algorithms.full_map.results import MapQueryResults, finish, order_states
from conin.algorithms.scoring.assignment import hmm_path_log_potential, log_potential
from conin.constrained_models import ConstrainedGraphicalModel
from conin.exceptions import InvalidInputError
from conin.graphical_models import (
    DynamicDiscreteBayesianNetwork,
    GraphicalModel,
    HiddenMarkovModel,
)
from conin.graphical_models.assignments import as_sequence
from conin.graphical_models.dynamic_bayesian_network import check_unroll_start
from conin.options import (
    Options,
    finish as finish_options,
    parse,
    start as start_options,
)
from conin.representations.methods import (
    MARGINAL_MAP_METHODS,
    check_method,
    representation_kind,
)
from conin.representations.pyomo import (
    PyomoHMM_MMAP_MINLP_Representation,
    PyomoMMAPMINLPRepresentation,
)
from conin.representations.unrolled import unrolled_evidence
from conin.util.progress import Progress, plural

from .pyomo.solve import _solve_mmap_minlp

METHODS = MARGINAL_MAP_METHODS
"""The ``method`` values of :func:`mmap_query`."""


def mmap_query(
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
    """Compute a marginal MAP assignment

    Finds the most likely states of the query ``variables`` given the
    evidence, where the variables in neither ``variables`` nor ``evidence`` are
    summed out.  (:func:`~conin.algorithms.full_map.fmap_query` maximizes over
    all of them instead.)  For a constrained model, only the assignments that
    satisfy the constraints are summed.

    The model is normalised to a constrained model (a bare model is used with
    no constraints), ``method`` selects a representation of it, and the query
    is solved on that representation.

    ========== ======================== ===================================
    ``method`` representation kind      models
    ========== ======================== ===================================
    ``minlp``  ``"pyomo_mmap_minlp"``   MN, BN, DBN, HMM, with linear
                                        ``pyomo`` or ``smoek`` constraints
    ========== ======================== ===================================

    The size of the MINLP is exponential in the number of variables that are
    summed out.

    Parameters
    ----------
    pgm : GraphicalModel or ConstrainedGraphicalModel
        A CONIN model or constrained model.
    method : str
        The string name of the inference method.
    variables : list, optional
        The query variables.  Those of a DBN are ``(name, t)``, and those of
        an HMM are the hidden nodes ``("H", t)``.  ``None`` stands for every
        variable that is not in the evidence, which is a full MAP query.
    evidence : dict or list, optional
        Observed variable assignments, as for
        :func:`~conin.algorithms.full_map.fmap_query`: ``{variable: state}``,
        keyed by ``(variable, time)`` for a DBN.  For a hidden Markov model,
        the observations (required): a list or tuple, or a dictionary keyed
        by the times ``0..T-1``.
    start : int, optional
        Initial time index for dynamic models (ignored by static models).
        Only ``0`` is supported.
    stop : int, optional
        Final time index for dynamic models (ignored by static models).
        For DBNs it defaults to the latest time in ``evidence`` and
        ``variables``, and at least ``1``.  For HMMs it defaults to the last
        observation, and the observations after it are ignored.
    options : conin.options.Options, optional
        The method options as one object; not with keywords.
    **option_keywords
        The method options (``solver="gurobi_direct_minlp"``, ...), listed in
        the inference API docs (:mod:`conin.options`).

    Returns
    -------
    MapQueryResults
        As for :func:`~conin.algorithms.full_map.fmap_query`, with at most one
        solution, a :class:`~conin.algorithms.marginal_map.MarginalMapSolution`.
        Its ``states`` are ``{variable: state}`` for the query variables (for
        an HMM, ``{time: hidden state}``), its ``log_potential`` is the log of
        the maximized marginal, and its ``solver_objective`` is the objective
        value of the MINLP, in its own scale.

    Raises
    ------
    InvalidInputError
        For an unknown ``method``, an invalid option value, query variables or
        evidence that do not fit the model, a model type or constraint family
        that the method does not support, a ``start`` that is not ``0`` for a
        DBN or HMM, or a ``stop`` past the last observation.
    TypeError
        If ``pgm`` is not a supported model type, or for an option that the
        method does not take.
    NotImplementedError
        For constraints that are not linear in the variables' indicators.
    RuntimeError
        If the solver is not available.

    Examples
    --------
    >>> import conin.examples.markov_network
    >>> from conin.algorithms.marginal_map import mmap_query
    >>> example = conin.examples.markov_network.abc_mn()
    >>> results = mmap_query(example, method="minlp", variables=["A"])  # doctest: +SKIP
    """
    check_method(method, METHODS, "marginal MAP method")
    what = f"mmap_query(method={method!r})"
    opts = parse("marginal_map", method, options, option_keywords, what)
    cmodel = ConstrainedGraphicalModel.ensure(pgm)
    start_options(opts, _context(cmodel), what)
    if variables is not None:
        variables = list(variables)
        if not variables:
            raise InvalidInputError(
                f"The variables of {what} must name at least one variable (or be "
                "None, for every variable that is not in the evidence)"
            )
    observed = None
    if isinstance(cmodel.model, (DynamicDiscreteBayesianNetwork, HiddenMarkovModel)):
        check_unroll_start(start)
    if isinstance(cmodel.model, HiddenMarkovModel):
        observed = as_sequence(
            evidence, f"evidence (the observations) of {what} on an HMM"
        )
        start, stop = _observed_time_range(observed, start, stop)
        observed = observed[: stop + 1]
    elif evidence is not None and not isinstance(evidence, dict):
        raise InvalidInputError(
            f"The evidence of {what} must be a dict, got {type(evidence).__name__}"
        )
    kind = representation_kind(method, cmodel, opts)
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
    progress = Progress(opts.progress)
    progress(f"{what} on the {kind!r} representation")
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
    results = _solve_mmap_query(repn, query)
    finish_options(opts, what)
    progress(
        f"Done: {results.termination_condition}, "
        f"{plural(len(results.solutions), 'solution')}"
    )
    return results


# ---------------------------------------------------------------------
# Step 4: one overload per backend, and one for its HMM representation
# ---------------------------------------------------------------------


def _minlp(repn: PyomoMMAPMINLPRepresentation, q: munch.Munch) -> MapQueryResults:
    """Solve an MN, BN or DBN query; score the solution on the (unrolled) model."""
    with_evidence = q.options.solution_with_evidence
    raw = _solve_mmap_minlp(
        repn,
        q,
        evidence=q.evidence,
        log_potential=lambda states: log_potential(repn.pgm, states),
    )
    if with_evidence:
        raw.map_states(lambda s: {**s.states, **(q.evidence or {})})
    return finish(order_states(raw, repn.nodes))


def _hmm_minlp(
    repn: PyomoHMM_MMAP_MINLP_Representation, q: munch.Munch
) -> MapQueryResults:
    """Solve an HMM query as its unrolled DBN; score the solution on the HMM."""
    times = repn.time_steps
    observed = dict(enumerate(q.observed))

    def score(states: dict[Any, Any]) -> float:
        return hmm_path_log_potential(
            q.model, [states["H", t] for t in times], observed
        )

    raw = _solve_mmap_minlp(
        repn,
        q,
        evidence=unrolled_evidence(q.observed, repn.start, repn.stop),
        log_potential=score,
    )
    order_states(raw, repn.nodes)
    return finish(raw.map_states(lambda s: {t: v for (_, t), v in s.states.items()}))


@ovld
def _solve_mmap_query(repn: PyomoMMAPMINLPRepresentation, q):
    return _minlp(repn, q)


@ovld
def _solve_mmap_query(repn: PyomoHMM_MMAP_MINLP_Representation, q):
    return _hmm_minlp(repn, q)

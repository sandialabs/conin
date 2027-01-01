"""The ``map_query`` entry point: full or marginal MAP, depending on the query variables.

:func:`map_query` only chooses the query: it calls
:func:`~conin.algorithms.map.full_map.fmap_query` if the query variables are all the
variables of the model (or are not given), and
:func:`~conin.algorithms.map.marginal_map.mmap_query` if they are some of them.
"""

from collections.abc import Collection
from typing import Any

from conin.algorithms.map.full_map import fmap_query
from conin.algorithms.map.query_checks import _structure_params
from conin.algorithms.map.results import MapQueryResults
from conin.algorithms.map.marginal_map import mmap_query
from conin.constrained_models import ConstrainedGraphicalModel
from conin.graphical_models import (
    DynamicDiscreteBayesianNetwork,
    GraphicalModel,
    HiddenMarkovModel,
)
from conin.graphical_models.assignments import as_sequence
from conin.options import Options


def _names_all_variables(
    cmodel: ConstrainedGraphicalModel,
    variables: Collection[Any],
    *,
    evidence: Any,
    start: int,
    stop: int | None,
) -> bool:
    """Whether the query ``variables`` are all the variables of the model.

    The variables of a DBN are those of the DBN unrolled over the time range of
    the query: its static nodes, and ``(name, t)`` for the dynamic ones.  Those
    of an HMM are the hidden nodes ``("H", t)``: its observations are always
    evidence, so the observed nodes ``("E", t)`` may be named or not.  An
    unknown variable makes this false (``mmap_query`` then rejects it).
    """
    named = set(variables)
    model: Any = cmodel.model
    if isinstance(model, HiddenMarkovModel):
        if stop is None:
            if isinstance(evidence, dict):
                stop = max(evidence, default=-1)
            else:
                what = "evidence (the observations) of map_query on an HMM"
                stop = len(as_sequence(evidence, what)) - 1
        times = range(start, stop + 1)
        hidden = {("H", t) for t in times}
        return hidden <= named <= hidden | {("E", t) for t in times}
    if isinstance(model, DynamicDiscreteBayesianNetwork):
        # The time range that both queries unroll the DBN over.
        params = _structure_params(
            "pyomo_mmap_minlp",
            cmodel,
            start=start,
            stop=stop,
            nodes=[*(evidence or ()), *variables],
        )
        times = range(params["start"], params["stop"] + 1)
        dynamic = {(node, t) for node in model.dynamic_nodes for t in times}
        return named == dynamic | set(model.nodes)
    return named == set(model.states)


def map_query(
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
    """Compute a full or marginal MAP assignment

    The query depends on ``variables``:

    * no query variables, or all the variables of the model:
      :func:`~conin.algorithms.map.full_map.fmap_query` finds the most likely states
      of all the variables;
    * some of the variables of the model (a strict subset):
      :func:`~conin.algorithms.map.marginal_map.mmap_query` finds their most likely
      states, with the variables in neither ``variables`` nor ``evidence``
      summed out.

    The two queries have different methods, so ``method`` (and the options)
    must be of the one that is called.  Both have ``"variable_elimination"``.

    Parameters
    ----------
    pgm : GraphicalModel or ConstrainedGraphicalModel
        A CONIN model or constrained model.
    method : str
        A method of ``fmap_query`` (``"integer_program"``, ``"toulbar2"``,
        ``"variable_elimination"``, ``"a_star"``, ``"viterbi"`` or
        ``"mvr_viterbi"``) or of ``mmap_query`` (``"minlp"`` or
        ``"variable_elimination"``).
    variables : list, optional
        The query variables.  The variables of a DBN are its static nodes, and
        ``(name, t)`` for the dynamic nodes and the times ``start..stop``.  Those of an HMM are the hidden nodes
        ``("H", t)``.
    evidence : dict or list, optional
        Observed variable assignments (for an HMM, the observations).  The
        evidence variables of a Markov or Bayesian network, or a DBN, are
        variables of the model: a query for all the *other* variables is a
        marginal MAP query, although it has nothing to sum out.
    start, stop : int, optional
        The time range of dynamic models (ignored by static models).
    options : conin.options.Options, optional
        The method options as one object; not with keywords.
    **option_keywords
        The method options.

    Returns
    -------
    MapQueryResults
        The results of ``fmap_query`` or ``mmap_query``.

    Raises
    ------
    InvalidInputError
        If ``method`` is not a method of the query that is called, and
        otherwise as for that query, which can raise other errors too.

    Examples
    --------
    >>> import conin.examples.markov_network
    >>> from conin.algorithms.map import map_query
    >>> example = conin.examples.markov_network.abc_mn()
    >>> results = map_query(example, method="variable_elimination")
    >>> sorted(results.solution.states)
    ['A', 'B', 'C']
    >>> results = map_query(example, method="variable_elimination", variables=["A"])
    >>> list(results.solution.states)
    ['A']
    """
    cmodel = ConstrainedGraphicalModel.ensure(pgm)
    if variables is not None:
        variables = list(variables)
    kwds: dict[str, Any] = dict(
        method=method,
        evidence=evidence,
        start=start,
        stop=stop,
        options=options,
        **option_keywords,
    )
    if not variables or _names_all_variables(
        cmodel, variables, evidence=evidence, start=start, stop=stop
    ):
        return fmap_query(cmodel, **kwds)
    return mmap_query(cmodel, variables=variables, **kwds)

"""What the full and marginal MAP queries share.

The facts about a query that its options depend on, its time range and the
structure parameters of its representation, and the query object that the
solvers get.
"""

from collections.abc import Collection, Sequence
from typing import Any

import munch

from conin.constrained_models import ConstrainedGraphicalModel
from conin.exceptions import InvalidInputError
from conin.graphical_models import (
    DiscreteBayesianNetwork,
    DynamicDiscreteBayesianNetwork,
    HiddenMarkovModel,
)
from conin.options import Context
from conin.representations.unrolled import DEFAULT_DBN_STOP, dbn_time_range, last_time
from conin.util.progress import QUIET, Progress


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
    :func:`_observed_time_range`).  The other kinds have no structure parameters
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


def fmap_query_args(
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
    """The query that ``fmap_query`` and ``mmap_query`` pass to the solvers.

    ``model`` is the queried model without its constraints (the solutions are
    scored on it).  ``variables`` are the query variables of a marginal MAP
    query (``None`` for every variable that is not in the evidence).  ``evidence`` is the evidence as given; for an HMM,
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

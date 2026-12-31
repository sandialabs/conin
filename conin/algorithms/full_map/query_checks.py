"""The MAP query object, and the checks shared by the integer-program and toulbar2 solvers.

Neither backend can run a partial MAP query (summing out the other variables
needs variable elimination).
"""

from collections.abc import Collection, Iterable
from typing import Any

import munch

from conin.util.progress import QUIET, Progress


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
    """The query that :func:`~conin.algorithms.full_map.fmap_query` passes to the solvers.

    ``model`` is the queried model without its constraints (the solutions are
    scored on it).  ``evidence`` is the evidence as given; for an HMM,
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


def reject_partial_query(
    variables: Collection[Any] | None, nodes: Iterable[Any]
) -> None:
    """Check that ``variables`` is empty or names every node of ``nodes``.

    Raises
    ------
    NotImplementedError
        For a partial MAP query (any other ``variables``).
    """
    if variables and set(variables) != set(nodes):
        raise NotImplementedError(
            "Partial MAP queries are only supported by "
            "method='variable_elimination'; this method needs variables=None or "
            f"every node (got variables={list(variables)!r})"
        )

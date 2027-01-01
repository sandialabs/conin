"""The solutions of marginal MAP queries.

A marginal MAP query returns the same
:class:`~conin.algorithms.map.results.MapQueryResults` as a full MAP query;
its solutions are :class:`MarginalMapSolution` objects.
"""

from dataclasses import dataclass

from conin.algorithms.map.results import MapSolution


@dataclass(frozen=True, kw_only=True)
class MarginalMapSolution(MapSolution):
    """The solution of :func:`~conin.algorithms.map.marginal_map.mmap_query`.

    A :class:`~conin.algorithms.map.results.MapSolution` whose ``states``
    are those of the query variables (for an HMM, ``{time: hidden state}``) and
    whose ``log_potential`` is the log of the maximized marginal: the sum of
    the potentials of the query variables' states with the evidence, over the
    states of the other variables that satisfy the constraints.  For a
    Bayesian network, DBN or HMM it is ``log P(q, e, C)``, where ``C`` is the
    event that the constraints hold; for a Markov network it is
    ``log P(q, e, C) + log Z``.
    """

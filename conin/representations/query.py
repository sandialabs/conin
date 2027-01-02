"""The query that the representations build their models for.

:class:`~conin.representations.MAPQueryData` is what ``create_model`` of the factor representations
(``"pyomo"``, ``"pyomo_strictly_feasible"``, ``"toulbar2"`` and
``"pyomo_mmap_minlp"``) and the variable elimination solver get: every node of
the (unrolled) model is either evidence, a query variable or a nuisance
variable.  :func:`~conin.algorithms.map.map_query` builds it and checks it
against the model (:mod:`conin.algorithms.map.query_checks`), so the
representations use it as it is.
"""

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from typing import Any

import munch


@dataclass(frozen=True)
class MAPQueryData:
    """The evidence, query variables and nuisance variables of one query.

    Attributes
    ----------
    evidence : dict
        ``{node: state}`` on the nodes of the (unrolled) model; for an HMM,
        the observations ``{("E", t): label}``.
    variables : tuple
        The query variables: the nodes whose states the query finds.  For a
        full MAP query, every node that is not evidence.
    nuisance : tuple
        The other nodes, which a marginal MAP query sums out (empty for a
        full MAP query).
    """

    evidence: Mapping[Any, Any] = field(default_factory=dict)
    variables: tuple[Any, ...] = ()
    nuisance: tuple[Any, ...] = ()

    @classmethod
    def of(
        cls,
        nodes: Iterable[Any],
        *,
        evidence: Mapping[Any, Any] | None = None,
        variables: Iterable[Any] | None = None,
    ) -> "MAPQueryData":
        """The query on ``nodes`` with ``evidence`` and the query ``variables``.

        ``variables=None`` means every node that is not evidence (a full MAP
        query); the nodes in neither are the nuisance variables.  Nothing is
        checked: the nodes of ``evidence`` and ``variables`` must be
        ``nodes``, and no query variable may be evidence.
        """
        evidence = dict(evidence or {})
        nodes = list(nodes)
        if variables is None:
            variables = [node for node in nodes if node not in evidence]
        variables = tuple(variables)
        query = set(variables)
        nuisance = tuple(
            node for node in nodes if node not in evidence and node not in query
        )
        return cls(evidence=evidence, variables=variables, nuisance=nuisance)

    def constraint_fields(self) -> munch.Munch:
        """``Munch(variables, evidence)``: the query's fields of the constraint ``data``.

        ``variables`` is a list and ``evidence`` a dict (copies).
        """
        return munch.Munch(variables=list(self.variables), evidence=dict(self.evidence))

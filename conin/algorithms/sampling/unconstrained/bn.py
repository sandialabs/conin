"""Forward (ancestral) sampling of Bayesian networks and DBNs without constraints."""

from typing import Any, cast

import numpy as np

from conin.graphical_models import DiscreteBayesianNetwork, DiscreteCPD


def _topological_cpds(bn: DiscreteBayesianNetwork) -> list[DiscreteCPD]:
    """The CPDs of ``bn``, each after the CPDs of its parents (in the order of ``bn.cpds`` otherwise)."""
    cpds = {cpd.node: cpd for cpd in bn.cpds}
    done: set[Any] = set()
    order: list[DiscreteCPD] = []
    pending = list(bn.cpds)
    while pending:
        rest = []
        for cpd in pending:
            if all(p in done for p in cpd.parents or ()):
                order.append(cpd)
                done.add(cpd.node)
            else:
                rest.append(cpd)
        # The network is acyclic (checked on construction), so each pass
        # places at least one CPD.
        assert len(rest) < len(pending), sorted(map(repr, cpds))
        pending = rest
    return order


def _forward_bn(
    bn: DiscreteBayesianNetwork, num_samples: int, rng: np.random.Generator
) -> list[dict[Any, Any]]:
    """Draw ``num_samples`` assignments ``{node: state}`` of ``bn``, in the order of ``bn.nodes``."""
    order = _topological_cpds(bn)
    # Each CPD as (node, parents, {parent key: (states, probabilities)}).
    tables = []
    for cpd in order:
        # A model's CPDs are normalised: their values are dicts keyed by
        # state (and by parent states first).
        values = cast(dict[Any, Any], cpd.values)
        if cpd.parents:
            rows = {
                key: (list(row), np.asarray(list(row.values()), dtype=float))
                for key, row in values.items()
            }
        else:
            row = values
            rows = {(): (list(row), np.asarray(list(row.values()), dtype=float))}
        tables.append((cpd.node, list(cpd.parents or ()), rows))
    samples = []
    for _ in range(num_samples):
        drawn: dict[Any, Any] = {}
        for node, parents, rows in tables:
            if not parents:
                key: Any = ()
            elif len(parents) == 1:
                key = drawn[parents[0]]
            else:
                key = tuple(drawn[p] for p in parents)
            states, probs = rows[key]
            drawn[node] = states[int(rng.choice(len(states), p=probs / probs.sum()))]
        samples.append({node: drawn[node] for node in bn.nodes})
    return samples

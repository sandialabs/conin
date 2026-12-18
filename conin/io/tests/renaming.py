"""Rename a model's nodes and states, to compare it with a loaded file.

A file format that keeps the tables but not the names (UAI numbers the
variables and their states, BIF writes states as strings) loads a model
equal to the original renamed, so tests compare the tables directly.
"""

from conin.graphical_models import (
    DiscreteCPD,
    DiscreteFactor,
    DiscreteMarkovNetwork,
    DiscreteBayesianNetwork,
)


def _rename_key(key, nodes, state):
    """A table key (a state, or a tuple of states of ``nodes``), renamed."""
    if len(nodes) == 1:
        return state(nodes[0], key)
    return tuple(state(n, s) for n, s in zip(nodes, key))


def renamed(model, node_names, state_names=None):
    """``model`` with its nodes and states renamed (the same tables).

    ``node_names`` maps each node to its new name; ``state_names(node, s)``
    gives the new name of state ``s`` of ``node`` (default: unchanged).
    """

    def state(node, s):
        return s if state_names is None else state_names(node, s)

    def name(node):
        return node_names[node]

    states = {name(n): [state(n, s) for s in model.states[n]] for n in model.nodes}
    if isinstance(model, DiscreteMarkovNetwork):
        factors = [
            DiscreteFactor(
                nodes=[name(n) for n in f.nodes],
                values={_rename_key(k, f.nodes, state): v for k, v in f.values.items()},
                default_value=f.default_value,
            )
            for f in model.factors
        ]
        return DiscreteMarkovNetwork(states=states, factors=factors)
    cpds = []
    for c in model.cpds:
        parents = list(c.parents or [])
        if parents:
            values = {
                _rename_key(k, parents, state): {
                    state(c.node, s): p for s, p in row.items()
                }
                for k, row in c.values.items()
            }
        else:
            values = {state(c.node, s): p for s, p in c.values.items()}
        cpds.append(
            DiscreteCPD(
                node=name(c.node),
                parents=[name(p) for p in parents] or None,
                values=values,
                default_value=c.default_value,
            )
        )
    return DiscreteBayesianNetwork(states=states, cpds=cpds)


def uai_renamed(model):
    """``model`` as UAI names it: ``var<i>`` for ``model.nodes[i]`` and its
    states numbered in order."""
    node_names = {n: f"var{i}" for i, n in enumerate(model.nodes)}
    return renamed(model, node_names, lambda n, s: model.states[n].index(s))

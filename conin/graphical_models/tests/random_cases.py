"""Small random models for the randomized tests (at most a few thousand
assignments, some with zero probabilities; ``tiny`` gives 1-2 nodes with
1-2 states).

Used by the cross-method tests (``conin/algorithms/tests``) and the round-trip
tests; they only build models, so tests of any layer may use them.
"""

import itertools

from conin.graphical_models import (
    DiscreteBayesianNetwork,
    DiscreteCPD,
    DiscreteFactor,
    DiscreteMarkovNetwork,
    DynamicDiscreteBayesianNetwork,
    TimeIndex,
    random_hmm,
)


def _weights(rng, n, zeros):
    """``n`` positive weights; with ``zeros``, some of them (not all) are 0."""
    w = rng.uniform(0.05, 1.0, size=n)
    if zeros:
        w[rng.random(n) < 0.25] = 0.0
        if not w.any():
            w[rng.integers(n)] = 1.0
    return w


def _distribution(rng, states, zeros):
    w = _weights(rng, len(states), zeros)
    return {s: float(p) for s, p in zip(states, w / w.sum())}


def _states(rng, nodes, tiny=False):
    """2-3 states per node; with ``tiny``, 1-2 (a node can have a single state)."""
    low, high = (1, 3) if tiny else (2, 4)
    return {n: list(range(int(rng.integers(low, high)))) for n in nodes}


def random_mn_case(rng, *, zeros=False, tiny=False):
    """A Markov network over 3-4 nodes: unary factors and random pair factors.

    With ``tiny``, 1-2 nodes with 1-2 states each.
    """
    count = int(rng.integers(1, 3)) if tiny else int(rng.integers(3, 5))
    nodes = ["A", "B", "C", "D"][:count]
    states = _states(rng, nodes, tiny)
    scopes = [[n] for n in nodes]
    scopes += [list(p) for p in itertools.combinations(nodes, 2) if rng.random() < 0.6]
    if len(nodes) >= 3 and rng.random() < 0.3:
        scopes.append(list(rng.choice(nodes, size=3, replace=False)))
    factors = []
    for scope in scopes:
        keys = list(itertools.product(*(states[n] for n in scope)))
        w = _weights(rng, len(keys), zeros)
        values = {k[0] if len(k) == 1 else k: float(v) for k, v in zip(keys, w)}
        factors.append(DiscreteFactor(nodes=[str(n) for n in scope], values=values))
    return DiscreteMarkovNetwork(states=states, factors=factors)


def random_bn_case(rng, *, zeros=False, tiny=False):
    """A Bayesian network over 3-5 nodes; each node has up to 2 earlier parents.

    With ``tiny``, 1-2 nodes with 1-2 states each.
    """
    count = int(rng.integers(1, 3)) if tiny else int(rng.integers(3, 6))
    nodes = ["A", "B", "C", "D", "E"][:count]
    states = _states(rng, nodes, tiny)
    cpds = []
    for i, node in enumerate(nodes):
        k = int(rng.integers(0, min(i, 2) + 1))
        parents = [str(p) for p in rng.choice(nodes[:i], size=k, replace=False)]
        cpds.append(_cpd(rng, node, parents, states, zeros))
    return DiscreteBayesianNetwork(states=states, cpds=cpds)


def _cpd(rng, node, parents, states, zeros, key=lambda n: n):
    if not parents:
        return DiscreteCPD(
            node=node, values=_distribution(rng, states[key(node)], zeros)
        )
    values = {}
    for pa in itertools.product(*(states[key(p)] for p in parents)):
        values[pa[0] if len(pa) == 1 else pa] = _distribution(
            rng, states[key(node)], zeros
        )
    return DiscreteCPD(node=node, parents=parents, values=values)


def random_dbn_case(rng, *, zeros=False, tiny=False):
    """A DBN with dynamic nodes A and B: A_t | A_{t-1} and B_t | A_t (, B_{t-1}).

    With ``tiny``, A and B have 1-2 states each.
    """
    t = TimeIndex()
    states = _states(rng, ["A", "B"], tiny)
    name = lambda node: node[0]  # noqa: E731
    cpds = [
        _cpd(rng, ("A", 0), [], states, zeros, name),
        _cpd(rng, ("A", t), [("A", t - 1)], states, zeros, name),
    ]
    if rng.random() < 0.5:
        # B_t | A_t, B_{t-1}, with its own CPD at time 0
        cpds.append(_cpd(rng, ("B", 0), [("A", 0)], states, zeros, name))
        cpds.append(_cpd(rng, ("B", t), [("A", t), ("B", t - 1)], states, zeros, name))
    else:
        # B_t | A_t at every time
        cpds.append(_cpd(rng, ("B", t), [("A", t)], states, zeros, name))
    return DynamicDiscreteBayesianNetwork(dynamic_states=states, cpds=cpds, t=t)


def random_hmm_case(rng, *, zeros=False, tiny=False):
    """A random HMM with 2-3 hidden and 2-3 observable states (1-2 with ``tiny``)."""
    low, high = (1, 3) if tiny else (2, 4)
    hidden = [f"h{i}" for i in range(int(rng.integers(low, high)))]
    observable = [f"o{i}" for i in range(int(rng.integers(low, high)))]
    hmm = random_hmm(hidden_states=hidden, observable_states=observable, rng=rng)
    if not zeros:
        return hmm
    # Zero out some transitions and emissions (each row keeps one entry).
    tables = {}
    for name, rows, cols in [
        ("transition_probs", hidden, hidden),
        ("emission_probs", hidden, observable),
    ]:
        table = dict(getattr(hmm, name))
        for a in rows:
            keep = cols[int(rng.integers(len(cols)))]
            for b in cols:
                if b != keep and rng.random() < 0.25:
                    table[a, b] = 0.0
            total = sum(table[a, b] for b in cols)
            for b in cols:
                table[a, b] /= total
        tables[name] = table
    return type(hmm)(
        start_probs=hmm.start_probs,
        hidden_states=hidden,
        observable_states=observable,
        **tables,
    )

"""Random graphical models, for tests, examples and experiments.

Every generator takes ``rng`` (None, a seed or a ``numpy.random.Generator``,
see :func:`conin.util.as_rng`); pass a seed for a reproducible model.
"""

import itertools
import math
from collections.abc import Iterable
from typing import Any

import numpy as np

from conin.exceptions import InvalidInputError
from conin.util import Util, as_rng
from conin.util.misc import RngLike
from conin.graphical_models.markov_network import DiscreteFactor, DiscreteMarkovNetwork
from conin.graphical_models.bayesian_network import (
    DiscreteCPD,
    DiscreteBayesianNetwork,
)
from conin.graphical_models.dynamic_bayesian_network import (
    DynamicDiscreteBayesianNetwork,
)
from conin.graphical_models.hidden_markov_model import HiddenMarkovModel
from conin.graphical_models.time_index import TimeIndex


def _check_count(name: str, value: int, minimum: int) -> None:
    if value < minimum:
        raise InvalidInputError(f"{name} must be at least {minimum}, not {value}")


def random_mn(
    *,
    num_nodes: int,
    num_factors: int,
    num_states: int,
    max_vars: int | None = None,
    density: float = 1.0,
    rng: RngLike = None,
) -> DiscreteMarkovNetwork:
    """Generate a random Markov network.

    The network has nodes ``"x0", ..., "x{num_nodes-1}"``, each with states
    ``0, ..., num_states-1``, and ``num_factors`` random factors.  Each factor
    is over 2 to ``max_vars`` (default: all) distinct random nodes, ordered by
    their number,
    and no two random factors are over the same nodes (a set of nodes that is
    already used is drawn again).  Each factor has a weight for a random
    subset of ``max(2, int(density * n))`` of the ``n`` combinations of their
    states (the other combinations have weight 0).  The log of each weight is
    uniform in ``[-5, 0]``.  A node that is in no random factor gets a unary
    factor with weight 1 for each state.

    The node names contain no ``"_"``, so the names that the pyomo backend
    gives the factors (their node names joined by ``"_"``) are unique.

    Parameters
    ----------
    num_nodes : int
        The number of nodes (at least 2).
    num_factors : int
        The number of random factors.
    num_states : int
        The number of states of each node (at least 1).
    max_vars : int or None, optional
        The maximum number of nodes of a factor (at least 2; larger values
        are capped at ``num_nodes``). None (the default) means no bound.
    density : float, optional
        The fraction of the state combinations of a factor that have a
        nonzero weight. Defaults to 1.0.
    rng : None, int or numpy.random.Generator, optional
        The random generator, or a seed for a new one.

    Returns
    -------
    DiscreteMarkovNetwork

    Raises
    ------
    InvalidInputError
        If a count is too small, or there are fewer than ``num_factors`` sets
        of 2 to ``max_vars`` nodes.
    """
    _check_count("num_nodes", num_nodes, 2)
    _check_count("num_states", num_states, 1)
    if max_vars is not None:
        _check_count("max_vars", max_vars, 2)
    rng = as_rng(rng)
    max_vars = num_nodes if max_vars is None else min(max_vars, num_nodes)
    num_scopes = sum(math.comb(num_nodes, size) for size in range(2, max_vars + 1))
    if num_factors > num_scopes:
        raise InvalidInputError(
            f"Cannot create {num_factors} factors over different nodes: there "
            f"are only {num_scopes} sets of 2 to {max_vars} of the "
            f"{num_nodes} nodes"
        )
    nodes = [f"x{r}" for r in range(num_nodes)]
    states = {node: list(range(num_states)) for node in nodes}
    factors = []
    scopes = set()
    for _ in range(num_factors):
        while True:
            size = int(rng.integers(2, max_vars + 1))
            scope = tuple(sorted(int(r) for r in rng.choice(num_nodes, size, False)))
            if scope not in scopes:
                break
        scopes.add(scope)
        vars_ = [nodes[r] for r in scope]
        rows = list(itertools.product(*[states[node] for node in vars_]))
        keep = rng.permutation(len(rows))[: max(2, int(len(rows) * density))]
        values = {rows[i]: math.exp(rng.uniform(-5, 0)) for i in keep}
        factors.append(DiscreteFactor(nodes=vars_, values=values))
    used = {node for factor in factors for node in factor.nodes}
    for node in nodes:
        if node not in used:
            factors.append(DiscreteFactor(nodes=[node], values=[1] * num_states))
    return DiscreteMarkovNetwork(states=states, factors=factors)


def _distribution(rng: np.random.Generator, states: list[Any]) -> dict[Any, float]:
    """A random distribution over ``states``."""
    return Util.normalize_dictionary({s: rng.random() for s in states})


def _random_cpd(
    rng: np.random.Generator,
    node: Any,
    parents: list[Any],
    states: dict[Any, list[Any]],
    name=lambda node: node,
) -> DiscreteCPD:
    """A CPD for ``node`` with random distributions; ``name`` maps a node to
    its key in ``states``."""
    if not parents:
        return DiscreteCPD(node=node, values=_distribution(rng, states[name(node)]))
    values = {}
    for row in itertools.product(*(states[name(p)] for p in parents)):
        key = row[0] if len(row) == 1 else row
        values[key] = _distribution(rng, states[name(node)])
    return DiscreteCPD(node=node, parents=parents, values=values)


def _choose(
    rng: np.random.Generator, candidates: list[Any], max_size: int | None
) -> list:
    """Up to ``max_size`` (None: all) of ``candidates``: a random number of
    them, in their order."""
    bound = len(candidates) if max_size is None else min(max_size, len(candidates))
    size = int(rng.integers(0, bound + 1))
    chosen = sorted(int(i) for i in rng.choice(len(candidates), size, False))
    return [candidates[i] for i in chosen]


def random_bn(
    *,
    num_nodes: int,
    num_states: int,
    max_parents: int | None = None,
    rng: RngLike = None,
) -> DiscreteBayesianNetwork:
    """Generate a random Bayesian network.

    The network has nodes ``"x0", ..., "x{num_nodes-1}"``, each with states
    ``0, ..., num_states-1``.  Each node gets between 0 and ``max_parents``
    parents, chosen at random among the nodes before it (so the graph is
    acyclic), and each row of its CPD is a random distribution.

    Parameters
    ----------
    num_nodes : int
        The number of nodes (at least 1).
    num_states : int
        The number of states of each node (at least 1).
    max_parents : int or None, optional
        The maximum number of parents of a node (at least 0). None (the
        default) means no bound.
    rng : None, int or numpy.random.Generator, optional
        The random generator, or a seed for a new one.

    Returns
    -------
    DiscreteBayesianNetwork

    Raises
    ------
    InvalidInputError
        If a count is too small.
    """
    _check_count("num_nodes", num_nodes, 1)
    _check_count("num_states", num_states, 1)
    if max_parents is not None:
        _check_count("max_parents", max_parents, 0)
    rng = as_rng(rng)
    nodes = [f"x{r}" for r in range(num_nodes)]
    states = {node: list(range(num_states)) for node in nodes}
    cpds = [
        _random_cpd(rng, node, _choose(rng, nodes[:i], max_parents), states)
        for i, node in enumerate(nodes)
    ]
    return DiscreteBayesianNetwork(states=states, cpds=cpds)


def random_dbn(
    *,
    num_nodes: int,
    num_states: int,
    max_parents: int | None = None,
    rng: RngLike = None,
) -> DynamicDiscreteBayesianNetwork:
    """Generate a random dynamic Bayesian network.

    The network has dynamic nodes ``"x0", ..., "x{num_nodes-1}"``, each with
    states ``0, ..., num_states-1``.  The parents of ``("xi", t)`` are
    between 0 and ``max_parents`` nodes chosen at random among the nodes
    before it at time ``t`` and all nodes at time ``t - 1``.  A node with a
    parent at time ``t - 1`` also gets its own CPD at time 0, whose parents
    are the template's parents at time ``t`` (moved to time 0); the template
    of any other node also applies at time 0.  Each row of a CPD is a random
    distribution.

    Parameters
    ----------
    num_nodes : int
        The number of dynamic nodes (at least 1).
    num_states : int
        The number of states of each node (at least 1).
    max_parents : int or None, optional
        The maximum number of parents of a node (at least 0). None (the
        default) means no bound.
    rng : None, int or numpy.random.Generator, optional
        The random generator, or a seed for a new one.

    Returns
    -------
    DynamicDiscreteBayesianNetwork

    Raises
    ------
    InvalidInputError
        If a count is too small.
    """
    _check_count("num_nodes", num_nodes, 1)
    _check_count("num_states", num_states, 1)
    if max_parents is not None:
        _check_count("max_parents", max_parents, 0)
    rng = as_rng(rng)
    t = TimeIndex()
    nodes = [f"x{r}" for r in range(num_nodes)]
    states = {node: list(range(num_states)) for node in nodes}
    name = lambda node: node[0]  # noqa: E731
    cpds = []
    for i, node in enumerate(nodes):
        candidates = [(p, 0) for p in nodes[:i]] + [(p, -1) for p in nodes]
        parents = _choose(rng, candidates, max_parents)
        if any(lag == -1 for _, lag in parents):
            # The template doesn't apply at time 0: give the node its own CPD
            now = [(p, 0) for p, lag in parents if lag == 0]
            cpds.append(_random_cpd(rng, (node, 0), now, states, name))
        template = [(p, t if lag == 0 else t - 1) for p, lag in parents]
        cpds.append(_random_cpd(rng, (node, t), template, states, name))
    return DynamicDiscreteBayesianNetwork(dynamic_states=states, cpds=cpds, t=t)


def random_hmm(
    *,
    hidden_states: Iterable[Any],
    observable_states: Iterable[Any],
    rng: RngLike = None,
) -> HiddenMarkovModel:
    """Generate a random hidden Markov model.

    Parameters
    ----------
    hidden_states : iterable
        Hidden state labels for the generated model, in its state order.
    observable_states : iterable
        Observable state labels for the generated model, in its state order.
    rng : None, int or numpy.random.Generator, optional
        The random generator, or a seed for a new one (see
        :func:`conin.util.as_rng`); pass a seed for a reproducible model.

    Returns
    -------
    HiddenMarkovModel
        Hidden Markov model with randomly generated start, transition, and
        emission probabilities.
    """
    rng = as_rng(rng)
    hidden_states, observable_states = list(hidden_states), list(observable_states)

    S = Util.normalize_dictionary({s: rng.random() for s in hidden_states})

    T = Util.normalize_2d_dictionary(
        {(a, b): rng.random() for a in hidden_states for b in hidden_states}
    )
    E = Util.normalize_2d_dictionary(
        {(s, o): rng.random() for s in hidden_states for o in observable_states}
    )

    return HiddenMarkovModel(
        start_probs=S,
        transition_probs=T,
        emission_probs=E,
        hidden_states=hidden_states,
        observable_states=observable_states,
    )

"""Tests for conin.graphical_models.random_models."""

import itertools
import math

import pytest

from conin.algorithms.inference import map_query
from conin.exceptions import InvalidInputError
from conin.graphical_models import (
    DiscreteBayesianNetwork,
    DiscreteMarkovNetwork,
    DynamicDiscreteBayesianNetwork,
    create_bn_from_dbn,
    random_bn,
    random_dbn,
    random_mn,
)


def _num(node):
    """The number of node ``"x<number>"``."""
    return int(node[1:])


def _scopes(pgm):
    """The sorted factor scopes, as tuples of node numbers."""
    return sorted(tuple(_num(n) for n in f.nodes) for f in pgm.factors)


def _factors_as_tuples(pgm):
    return [(tuple(f.nodes), dict(f.values)) for f in pgm.factors]


def _brute_force_map(pgm):
    """The largest product of the factor values, over all assignments."""
    nodes = list(pgm.nodes)
    best = 0.0
    for assignment in itertools.product(*[pgm.states_of(n) for n in nodes]):
        x = dict(zip(nodes, assignment))
        value = 1.0
        for f in pgm.factors:
            key = tuple(x[n] for n in f.nodes)
            key = key[0] if len(key) == 1 else key
            value *= f.values.get(key, f.default_value)
        best = max(best, value)
    return best


@pytest.mark.parametrize("seed", range(5))
@pytest.mark.parametrize("N,M,k,max_vars", [(3, 2, 2, 2), (4, 3, 3, 3), (5, 4, 2, 3)])
def test_mn_structure(seed, N, M, k, max_vars):
    pgm = random_mn(
        rng=seed, num_nodes=N, num_factors=M, num_states=k, max_vars=max_vars
    )
    assert isinstance(pgm, DiscreteMarkovNetwork)
    assert set(pgm.nodes) == {f"x{r}" for r in range(N)}
    assert all(list(pgm.states_of(n)) == list(range(k)) for n in pgm.nodes)

    random_factors = pgm.factors[:M]
    # The nodes of a factor are ordered by number, and no two factors have
    # the same nodes
    assert len({tuple(f.nodes) for f in random_factors}) == M
    for f in random_factors:
        assert 2 <= len(f.nodes) <= max_vars
        nums = [_num(n) for n in f.nodes]
        assert nums == sorted(set(nums))
        # density=1.0: every state combination has a weight
        assert len(f.values) == k ** len(f.nodes)
        assert all(math.exp(-5) <= w <= 1 for w in f.values.values())

    # The other factors are uniform unary factors for the unused nodes
    used = {r for f in random_factors for r in f.nodes}
    extra = pgm.factors[M:]
    assert {f.nodes[0] for f in extra} == set(pgm.nodes) - used
    for f in extra:
        assert len(f.nodes) == 1
        assert list(f.values.values()) == [1] * k


def test_every_scope_used():
    # There are exactly 3 pairs of 3 nodes, so every pair gets a factor
    pgm = random_mn(rng=0, num_nodes=3, num_factors=3, num_states=2, max_vars=2)
    assert _scopes(pgm) == [(0, 1), (0, 2), (1, 2)]


def test_too_many_factors():
    with pytest.raises(InvalidInputError, match="only 3 sets of 2 to 2 of the 3 nodes"):
        random_mn(rng=0, num_nodes=3, num_factors=4, max_vars=2)


def test_max_vars_larger_than_N():
    pgm = random_mn(rng=0, num_nodes=3, num_factors=4, num_states=2, max_vars=5)
    assert _scopes(pgm) == [
        (0, 1),
        (0, 1, 2),
        (0, 2),
        (1, 2),
    ]


def test_unused_nodes_get_unary_factors():
    # One pairwise factor cannot cover five nodes
    pgm = random_mn(rng=0, num_nodes=5, num_factors=1, num_states=2, max_vars=2)
    assert set(pgm.nodes) == {"x0", "x1", "x2", "x3", "x4"}
    assert len(pgm.factors) == 4
    assert [len(f.nodes) for f in pgm.factors] == [2, 1, 1, 1]


@pytest.mark.parametrize("seed", range(5))
def test_unique_factor_names(seed):
    """The factor names of the pyomo backend (nodes joined by "_") are unique."""
    pgm = random_mn(rng=seed, num_nodes=4, num_factors=8, num_states=2, max_vars=3)
    assert not any("_" in node for node in pgm.nodes)
    names = ["_".join(f.nodes) for f in pgm.factors]
    assert len(set(names)) == len(names)


@pytest.mark.parametrize("density", [0.0, 0.3, 0.5])
def test_density(density):
    pgm = random_mn(
        rng=1, num_nodes=4, num_factors=3, num_states=3, max_vars=3, density=density
    )
    for f in pgm.factors[:3]:
        n = 3 ** len(f.nodes)
        assert len(f.values) == max(2, int(n * density))
        assert f.default_value == 0


@pytest.mark.parametrize("seed", range(5))
@pytest.mark.parametrize("density", [1.0, 0.7])
def test_map_query_matches_brute_force(seed, density):
    pgm = random_mn(
        rng=seed, num_nodes=4, num_factors=4, num_states=2, max_vars=3, density=density
    )
    best = _brute_force_map(pgm)
    if best == 0:
        pytest.skip("every assignment has weight 0")
    results = map_query(pgm, method="variable_elimination")
    x = results.solution.states

    value = 1.0
    for f in pgm.factors:
        key = tuple(x[n] for n in f.nodes)
        key = key[0] if len(key) == 1 else key
        value *= f.values.get(key, f.default_value)
    assert value == pytest.approx(best)


@pytest.mark.parametrize("seed", range(5))
@pytest.mark.parametrize("num_nodes,num_states,max_parents", [(1, 2, 2), (5, 3, 2)])
def test_bn_structure(seed, num_nodes, num_states, max_parents):
    pgm = random_bn(
        num_nodes=num_nodes, num_states=num_states, max_parents=max_parents, rng=seed
    )
    assert isinstance(pgm, DiscreteBayesianNetwork)
    assert pgm.nodes == [f"x{r}" for r in range(num_nodes)]
    assert all(pgm.states_of(n) == list(range(num_states)) for n in pgm.nodes)
    for cpd in pgm.cpds:
        parents = list(cpd.parents or [])
        assert len(parents) <= max_parents
        # The parents come before the node, so the graph is acyclic
        assert all(_num(p) < _num(cpd.node) for p in parents)


def test_bn_max_parents_zero():
    pgm = random_bn(num_nodes=4, max_parents=0, rng=0)
    assert all(not cpd.parents for cpd in pgm.cpds)


@pytest.mark.parametrize("seed", range(10))
def test_dbn_structure(seed):
    pgm = random_dbn(num_nodes=3, num_states=2, max_parents=2, rng=seed)
    assert isinstance(pgm, DynamicDiscreteBayesianNetwork)
    assert pgm.dynamic_nodes == ["x0", "x1", "x2"]
    for cpd in pgm.cpds:
        assert len(cpd.parents or []) <= 2


@pytest.mark.parametrize(
    "make", [random_mn, random_bn, random_dbn], ids=["mn", "bn", "dbn"]
)
def test_seed(make):
    a, b, c = make(rng=7), make(rng=7), make(rng=8)
    assert _values(a) == _values(b)
    assert _values(a) != _values(c)


def _values(pgm):
    """The factors or CPDs of a model, as comparable values."""
    if isinstance(pgm, DiscreteMarkovNetwork):
        return _factors_as_tuples(pgm)
    if isinstance(pgm, DynamicDiscreteBayesianNetwork):
        # TimeIndex objects compare by identity: compare the unrolled network
        pgm = create_bn_from_dbn(dbn=pgm, start=0, stop=2)
    return [(cpd.node, cpd.parents, cpd.values) for cpd in pgm.cpds]


@pytest.mark.parametrize(
    "make,kwargs",
    [
        (random_mn, dict(num_nodes=1)),
        (random_mn, dict(num_states=0)),
        (random_mn, dict(max_vars=1)),
        (random_bn, dict(num_nodes=0)),
        (random_bn, dict(max_parents=-1)),
        (random_dbn, dict(num_states=0)),
    ],
)
def test_invalid_counts(make, kwargs):
    with pytest.raises(InvalidInputError, match="must be at least"):
        make(**kwargs)


@pytest.mark.parametrize("seed", range(5))
def test_bn_and_dbn_map_query_run(seed):
    results = map_query(random_bn(num_nodes=5, rng=seed), method="variable_elimination")
    assert results.termination_condition == "ok"
    dbn = random_dbn(rng=seed)
    results = map_query(dbn, method="variable_elimination", start=0, stop=2)
    assert results.termination_condition == "ok"

"""MAP queries on the random models of conin.graphical_models.random_models."""

import itertools

import pytest

from conin.algorithms.map.full_map import fmap_query
from conin.graphical_models import (
    random_bn,
    random_dbn,
    random_mn,
)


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
@pytest.mark.parametrize("density", [1.0, 0.7])
def test_fmap_query_matches_brute_force(seed, density):
    pgm = random_mn(
        rng=seed, num_nodes=4, num_factors=4, num_states=2, max_vars=3, density=density
    )
    best = _brute_force_map(pgm)
    if best == 0:
        pytest.skip("every assignment has weight 0")
    results = fmap_query(pgm, method="variable_elimination")
    x = results.solution.states

    value = 1.0
    for f in pgm.factors:
        key = tuple(x[n] for n in f.nodes)
        key = key[0] if len(key) == 1 else key
        value *= f.values.get(key, f.default_value)
    assert value == pytest.approx(best)


@pytest.mark.parametrize("seed", range(5))
def test_bn_and_dbn_fmap_query_run(seed):
    results = fmap_query(
        random_bn(num_nodes=5, num_states=3, max_parents=2, rng=seed),
        method="variable_elimination",
    )
    assert results.termination_condition == "optimal"
    dbn = random_dbn(num_nodes=3, num_states=2, max_parents=2, rng=seed)
    results = fmap_query(dbn, method="variable_elimination", start=0, stop=2)
    assert results.termination_condition == "optimal"

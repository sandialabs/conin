"""The method table shared by map_query and log_probability_query."""

import importlib

import pytest

from conin.representations.methods import (
    LOG_PROBABILITY_METHODS,
    FULL_MAP_METHODS,
    MARGINAL_MAP_METHODS,
    REPRESENTATION_KINDS,
    check_method,
    representation_kind,
)

fmq = importlib.import_module("conin.algorithms.map.full_map.query")
mmq = importlib.import_module("conin.algorithms.map.marginal_map.query")
lpq = importlib.import_module("conin.algorithms.scoring.query")


def test_every_method_has_a_representation_kind():
    assert set(FULL_MAP_METHODS) | set(LOG_PROBABILITY_METHODS) == set(
        REPRESENTATION_KINDS
    )


def test_the_entry_points_use_the_table():
    assert fmq.METHODS is FULL_MAP_METHODS
    assert mmq.METHODS is MARGINAL_MAP_METHODS
    assert set(MARGINAL_MAP_METHODS) <= set(FULL_MAP_METHODS)
    assert lpq.METHODS is LOG_PROBABILITY_METHODS


def test_a_method_of_both_queries_runs_on_the_same_kind():
    for method in set(FULL_MAP_METHODS) & set(LOG_PROBABILITY_METHODS):
        assert lpq._representation_kind(method) == representation_kind(method, None, {})


def test_check_method():
    check_method("viterbi", FULL_MAP_METHODS, "inference type")
    with pytest.raises(
        ValueError, match="Unsupported thing: bogus. Expected one of: a, b"
    ):
        check_method("bogus", ("a", "b"), "thing")

"""The public map_query runs full MAP queries with fmap_query and marginal ones with mmap_query."""

import importlib
import inspect

import pytest

from conin.algorithms.map import map_query
from conin.algorithms.map.full_map import fmap_query
from conin.algorithms.map.marginal_map import mmap_query

query_module = importlib.import_module("conin.algorithms.map.query")


def _parameters(function, *, without=()):
    """``{name: default}`` of the parameters, except ``without``."""
    parameters = inspect.signature(function).parameters
    return {k: p.default for k, p in parameters.items() if k not in without}


def test_the_queries_take_the_same_arguments():
    # Only the marginal query takes (and needs) the query variables.
    without = ("variables",)
    assert _parameters(fmap_query) == _parameters(map_query, without=without)
    assert _parameters(mmap_query, without=without) == _parameters(fmap_query)
    assert _parameters(mmap_query)["variables"] is inspect.Parameter.empty


@pytest.mark.parametrize(
    "variables,called,passed",
    [
        ({}, "fmap_query", {}),
        (dict(variables=None), "fmap_query", {}),
        (dict(variables=[]), "fmap_query", {}),
        (dict(variables=["A"]), "mmap_query", dict(variables=["A"])),
    ],
)
def test_map_query_dispatches_on_the_variables(monkeypatch, variables, called, passed):
    calls = []
    for name in ("fmap_query", "mmap_query"):
        monkeypatch.setattr(
            query_module,
            name,
            lambda *args, _name=name, **kwds: calls.append((_name, args, kwds)),
        )
    kwds = dict(
        method="a_star",
        evidence={"B": 0},
        start=0,
        stop=3,
        options=None,
        max_time=1.0,
    )
    map_query("model", **variables, **kwds)
    assert calls == [(called, ("model",), {**kwds, **passed})]

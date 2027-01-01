"""The public map_query runs the query with full_map's fmap_query."""

import importlib
import inspect

from conin.algorithms.map import map_query
from conin.algorithms.map.full_map import fmap_query

query_module = importlib.import_module("conin.algorithms.map.query")


def test_map_query_and_fmap_query_have_the_same_signature():
    assert inspect.signature(map_query) == inspect.signature(fmap_query)


def test_map_query_passes_every_argument_to_fmap_query(monkeypatch):
    calls = []

    def recording_fmap_query(*args, **kwds):
        calls.append((args, kwds))
        return "results"

    monkeypatch.setattr(query_module, "fmap_query", recording_fmap_query)
    kwds = dict(
        method="a_star",
        variables=["A"],
        evidence={"B": 0},
        start=0,
        stop=3,
        options=None,
        max_time=1.0,
    )
    assert map_query("model", **kwds) == "results"
    assert calls == [(("model",), kwds)]

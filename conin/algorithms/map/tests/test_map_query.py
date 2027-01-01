"""map_query calls fmap_query or mmap_query, depending on the query variables."""

import importlib

import pyomo.environ as pyo
import pytest

import conin.examples.bayesian_network as bex
import conin.examples.dynamic_bayesian_network as dex
import conin.examples.hidden_markov_model as hex_
import conin.examples.markov_network as mex
from conin.algorithms.map.full_map import fmap_query
from conin.algorithms.map import map_query
from conin.algorithms.map.marginal_map import MarginalMapSolution, mmap_query
from conin.exceptions import InvalidInputError
from conin.graphical_models import (
    DiscreteCPD,
    DynamicDiscreteBayesianNetwork,
    TimeIndex,
    create_bn_from_dbn,
)

mq = importlib.import_module("conin.algorithms.map.query")

try:
    minlp_solver_available = pyo.SolverFactory("gurobi_direct_minlp").available(
        exception_flag=False
    )
except Exception:
    minlp_solver_available = False


@pytest.fixture
def called(monkeypatch):
    """The calls ``(query, model, keywords)`` that map_query makes."""
    calls = []
    for name in ("fmap_query", "mmap_query"):
        monkeypatch.setattr(
            mq, name, lambda pgm, name=name, **kwds: calls.append((name, pgm, kwds))
        )
    return calls


def static_node_dbn():
    """A DBN with a static node S and a dynamic node A."""
    t = TimeIndex()
    return DynamicDiscreteBayesianNetwork(
        states={"S": [0, 1]},
        dynamic_states={"A": [0, 1]},
        cpds=[
            DiscreteCPD(node="S", values=[0.4, 0.6]),
            DiscreteCPD(node=("A", 0), values=[0.9, 0.1]),
            DiscreteCPD(
                node=("A", t),
                parents=[("A", t - 1)],
                values={0: [0.2, 0.8], 1: [0.9, 0.1]},
            ),
        ],
        t=t,
    )


def nodes(names, times):
    return [(name, t) for name in names for t in times]


FULL, MARGINAL = "fmap_query", "mmap_query"
OBSERVED = ["o0", "o1", "o0"]


@pytest.mark.parametrize(
    "pgm, kwds, expected",
    [
        # Static models
        (mex.abc_mn(), dict(), FULL),
        (mex.abc_mn(), dict(variables=[]), FULL),
        (mex.abc_mn(), dict(variables=["C", "A", "B"]), FULL),
        (mex.abc_mn(), dict(variables={"A", "B", "C"}, evidence={"A": 0}), FULL),
        (mex.abc_mn(), dict(variables=["A"]), MARGINAL),
        (mex.abc_mn(), dict(variables=["A", "B"]), MARGINAL),
        (mex.abc_mn(), dict(variables=["B", "C"], evidence={"A": 0}), MARGINAL),
        (bex.cancer_bn(), dict(variables=list(bex.cancer_bn().nodes)), FULL),
        (bex.cancer_bn(), dict(variables=["Cancer"]), MARGINAL),
        # DBNs: over 0..1, 0..stop, or to the latest time that the query names
        (dex.simple1_dbn(), dict(), FULL),
        (dex.simple1_dbn(), dict(variables=nodes("AB", range(2))), FULL),
        (dex.simple1_dbn(), dict(variables=nodes("AB", range(3))), FULL),
        (dex.simple1_dbn(), dict(variables=nodes("AB", range(2)), stop=2), MARGINAL),
        (
            dex.simple1_dbn(),
            dict(variables=nodes("AB", range(2)), evidence={("A", 2): 0}),
            MARGINAL,
        ),
        (dex.simple1_dbn(), dict(variables=[("A", 1)]), MARGINAL),
        # HMMs: the hidden nodes
        (hex_.sticky_hmm(), dict(evidence=OBSERVED), FULL),
        (
            hex_.sticky_hmm(),
            dict(variables=nodes("H", range(3)), evidence=OBSERVED),
            FULL,
        ),
        (
            hex_.sticky_hmm(),
            dict(variables=nodes("HE", range(3)), evidence=OBSERVED),
            FULL,
        ),
        (
            hex_.sticky_hmm(),
            dict(variables=nodes("H", range(2)), evidence=OBSERVED, stop=1),
            FULL,
        ),
        (
            hex_.sticky_hmm(),
            dict(variables=nodes("H", range(3)), evidence=dict(enumerate(OBSERVED))),
            FULL,
        ),
        (
            hex_.sticky_hmm(),
            dict(variables=nodes("H", range(2)), evidence=OBSERVED),
            MARGINAL,
        ),
    ],
)
def test_the_query_that_is_called(called, pgm, kwds, expected):
    map_query(pgm, method="m", **kwds)
    assert [name for name, _, _ in called] == [expected]


def test_static_nodes_of_a_dbn(called):
    dbn = static_node_dbn()
    everything = list(create_bn_from_dbn(dbn=dbn, start=0, stop=2).nodes)
    assert "S" in everything
    map_query(dbn, method="m", variables=everything)
    map_query(dbn, method="m", variables=[n for n in everything if n != "S"])
    assert [name for name, _, _ in called] == [FULL, MARGINAL]


def test_the_arguments_are_passed_on(called):
    mn = mex.abc_mn()
    map_query(mn, method="m", evidence={"B": 1}, stop=3, progress=True)
    map_query(mn, method="m", variables=("A",), evidence={"B": 1}, solver="s")
    common = dict(method="m", evidence={"B": 1}, start=0, options=None)
    assert [kwds for _, _, kwds in called] == [
        dict(common, stop=3, progress=True),
        dict(common, stop=None, variables=["A"], solver="s"),
    ]
    assert all(cmodel.model is mn for _, cmodel, _ in called)


def test_full_map():
    mn = mex.abc_mn()
    expected = fmap_query(mn, method="variable_elimination").solution
    for variables in (None, ["A", "B", "C"]):
        results = map_query(mn, method="variable_elimination", variables=variables)
        assert results.solution == expected


def test_full_map_of_an_hmm():
    hmm = hex_.sticky_hmm()
    results = map_query(
        hmm, method="viterbi", variables=nodes("H", range(3)), evidence=OBSERVED
    )
    expected = fmap_query(hmm, method="viterbi", evidence=OBSERVED).solution
    assert results.solution == expected


@pytest.mark.parametrize(
    "method",
    [
        "variable_elimination",
        pytest.param(
            "minlp",
            marks=pytest.mark.skipif(
                not minlp_solver_available, reason="gurobi (>= 12) not installed"
            ),
        ),
    ],
)
@pytest.mark.parametrize(
    "pgm, kwds",
    [
        (mex.abc_mn(), dict(variables=["A"])),
        (dex.simple1_dbn(), dict(variables=[("A", 2)])),
        (hex_.sticky_hmm(), dict(variables=[("H", 1)], evidence=OBSERVED)),
    ],
)
def test_marginal_map(pgm, kwds, method):
    solution = map_query(pgm, method=method, **kwds).solution
    assert type(solution) is MarginalMapSolution
    assert solution == mmap_query(pgm, method=method, **kwds).solution


def test_invalid_queries():
    mn = mex.abc_mn()
    # The method must be one of the query that is called.
    with pytest.raises(InvalidInputError, match="marginal MAP method: viterbi"):
        map_query(mn, method="viterbi", variables=["A"])
    with pytest.raises(InvalidInputError, match="inference type: minlp"):
        map_query(mn, method="minlp")
    with pytest.raises(InvalidInputError, match="observations"):
        map_query(hex_.sticky_hmm(), method="viterbi", variables=[("H", 0)])
    with pytest.raises(TypeError):
        map_query("model", method="viterbi", variables=["A"])


@pytest.mark.skipif(not minlp_solver_available, reason="gurobi (>= 12) not installed")
def test_unknown_variable():
    with pytest.raises(InvalidInputError, match="Unknown query variable 'X'"):
        map_query(mex.abc_mn(), method="minlp", variables=["A", "B", "C", "X"])

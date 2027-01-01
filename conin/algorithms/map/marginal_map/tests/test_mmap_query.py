"""Marginal MAP queries: mmap_query, and map_query(variables=...)."""

import itertools
import math

import pytest

import conin.examples.bayesian_network as bex
import conin.examples.dynamic_bayesian_network as dex
import conin.examples.hidden_markov_model as hex_
import conin.examples.markov_network as mex
from conin.algorithms.map import map_query
from conin.algorithms.map.marginal_map import mmap_query
from conin.algorithms.scoring import log_potential
from conin.constrained_models import ConstrainedGraphicalModel
from conin.constraints import smoek_constraint_fn
from conin.exceptions import InvalidInputError
from conin.representations.methods import FULL_MAP_METHODS, MARGINAL_MAP_METHODS
from conin.util.progress import messages


def _ve(pgm, **kwds):
    return mmap_query(pgm, method="variable_elimination", **kwds)


# ---------------------------------------------------------------------
# Bayesian networks
# ---------------------------------------------------------------------


@pytest.mark.parametrize(
    "evidence",
    [
        {"test-result1": 0},
        {"test-result1": 0, "test-result2": 1},
        {"test-result1": 0, "test-result2": 0},
    ],
    ids=["one_positive", "one_positive_and_one_negative", "two_positive"],
)
def test_dbda_5_1_bn(evidence):
    results = _ve(bex.dbda_5_1_bn(), variables=["disease-state"], evidence=evidence)
    assert results.solution.states == {"disease-state": 1}


@pytest.mark.parametrize(
    "variables,evidence,expected",
    [
        (["B"], {"W": "w", "G": "g"}, {"B": "-b"}),
        (["B"], {"A": "-a"}, {"B": "-b"}),
        (["W", "G"], {"A": "a"}, {"W": "w", "G": "-g"}),
        (["W", "G"], {"B": "b"}, {"W": "w", "G": "-g"}),
        (["B"], {"R": "r", "W": "-w"}, {"B": "-b"}),
    ],
)
def test_holmes_bn(variables, evidence, expected):
    results = _ve(bex.holmes_bn(), variables=variables, evidence=evidence)
    assert results.solution.states == expected


def test_all_the_variables_is_the_full_query():
    bn = bex.cancer_bn()
    full = map_query(bn, method="variable_elimination").solution
    named = _ve(bn, variables=list(bn.nodes)).solution
    assert named == full
    assert named.log_potential is not None


def test_map_query_runs_it():
    kwds = dict(method="variable_elimination", variables=["Cancer"])
    bn = bex.cancer_bn()
    assert map_query(bn, **kwds).solution == mmap_query(bn, **kwds).solution


# ---------------------------------------------------------------------
# DBNs
# ---------------------------------------------------------------------


def test_dbn_stop_defaults_to_the_last_query_variable_time():
    dbn = dex.simple1_dbn()
    results = _ve(dbn, variables=[("A", 2)])
    assert list(results.solution.states) == [("A", 2)]
    with pytest.raises(InvalidInputError, match="Unknown query variable"):
        _ve(dbn, variables=[("A", 2)], stop=1)


# ---------------------------------------------------------------------
# HMMs
# ---------------------------------------------------------------------

OBSERVED = ["o0", "o1", "o1", "o0", "o1"]


@smoek_constraint_fn()
def _h0_at_time_2(model, data):
    return [model.V("H", 2, "h0") == 1]


def _hmm_marginals(hmm, observed, times, holds):
    """``{states at times: log of the summed P(hidden, observed)}``."""
    totals = {}
    for path in itertools.product(hmm.hidden_states, repeat=len(observed)):
        if holds(path):
            key = tuple(path[t] for t in times)
            p = math.exp(log_potential(hmm, list(path), observed=observed))
            totals[key] = totals.get(key, 0.0) + p
    return totals


@pytest.mark.parametrize("constrained", [False, True])
@pytest.mark.parametrize("times", [(1,), (0, 3), (1, 2, 4), (0, 1, 2, 3, 4)])
@pytest.mark.parametrize("as_dict", [False, True])
def test_hmm_matches_brute_force(constrained, times, as_dict):
    # Naming some of the hidden nodes raised KeyError.
    hmm = hex_.sticky_hmm()
    model = ConstrainedGraphicalModel(hmm, _h0_at_time_2) if constrained else hmm
    totals = _hmm_marginals(
        hmm, OBSERVED, times, lambda path: not constrained or path[2] == "h0"
    )
    evidence = dict(enumerate(OBSERVED)) if as_dict else OBSERVED
    results = _ve(model, variables=[("H", t) for t in times], evidence=evidence)
    states = results.solution.states
    assert list(states) == list(times)
    assert totals[tuple(states.values())] == pytest.approx(max(totals.values()))
    # Scored only if nothing is summed out, as for the other models.
    assert (results.solution.log_potential is None) == (len(times) < len(OBSERVED))


def test_hmm_stop():
    kwds = dict(variables=[("H", 1)], evidence=OBSERVED)
    assert set(_ve(hex_.sticky_hmm(), stop=2, **kwds).solution.states) == {1}
    with pytest.raises(InvalidInputError, match="past the last observation"):
        _ve(hex_.sticky_hmm(), stop=9, **kwds)


@pytest.mark.parametrize(
    "variable,match",
    [(("E", 0), "both a query variable and evidence"), (("H", 9), "Unknown")],
)
def test_hmm_bad_query_variables(variable, match):
    with pytest.raises(InvalidInputError, match=match):
        _ve(hex_.sticky_hmm(), variables=[variable], evidence=OBSERVED)


# ---------------------------------------------------------------------
# Methods and arguments
# ---------------------------------------------------------------------


@pytest.mark.parametrize(
    "method", sorted(set(FULL_MAP_METHODS) - set(MARGINAL_MAP_METHODS))
)
@pytest.mark.parametrize("query", [map_query, mmap_query])
def test_the_full_map_methods_are_not_implemented(query, method):
    # Also if the variables are all those of the model.
    for variables in (["A"], ["A", "B", "C"]):
        with pytest.raises(
            NotImplementedError, match="only supported by method='variable_elimination'"
        ):
            query(mex.abc_mn(), method=method, variables=variables)


def test_unknown_method():
    with pytest.raises(InvalidInputError, match="Unsupported inference type: typo"):
        mmap_query(mex.abc_mn(), method="typo", variables=["A"])


def test_variables_are_needed():
    with pytest.raises(InvalidInputError, match="at least one variable"):
        _ve(mex.abc_mn(), variables=[])


def test_repeated_variables_count_once():
    results = _ve(mex.abc_mn(), variables=["B", "A", "B"])
    assert list(results.solution.states) == ["A", "B"]


def test_options(capsys):
    results = _ve(
        mex.abc_mn(),
        variables=["A"],
        evidence={"B": 0},
        solution_with_evidence=True,
        progress=True,
    )
    assert results.solution.states == {"A": 2, "B": 0}
    lines = messages(capsys.readouterr().out)
    assert lines[0].startswith("map_query(method='variable_elimination') on the ")
    assert lines[-1] == "Done: optimal, 1 solution"
    with pytest.raises(TypeError, match="Unexpected options .*: solver"):
        _ve(mex.abc_mn(), variables=["A"], solver="glpk")

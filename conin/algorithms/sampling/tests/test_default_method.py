"""Tests for the default method of ``sample`` (``default_method``)."""

import importlib

import pytest

import conin.algorithms.sampling.unconstrained.tests.dbn_examples as dbn_examples
import conin.examples.bayesian_network as bn_examples
import conin.examples.hidden_markov_model as tc
from conin.algorithms.sampling import default_method, sample
from conin.constrained_models import ConstrainedGraphicalModel
from conin.constraints import FactorOracleConstraint
from conin.examples.markov_network import abc_mn
from conin.examples.tests.builders import in_family
from conin.exceptions import InvalidInputError
from conin.tests.optional import needs_torch

query = importlib.import_module("conin.algorithms.sampling.query")

OBSERVED = ["o0"] * 11


@pytest.mark.parametrize(
    "model, evidence, expected",
    [
        (bn_examples.cancer_bn(), None, "forward"),
        (dbn_examples.create_ddbn0(), None, "forward"),
        (tc.sticky_hmm(), None, "forward"),
        (ConstrainedGraphicalModel(tc.sticky_hmm()), None, "forward"),
        (tc.sticky_hmm(), OBSERVED, "ffbs"),
        # Without observations mvr_ffbs cannot run.
        (tc.sticky_h0_count_hmm(), None, "rejection"),
        (in_family(tc.sticky_h0_count_hmm(), "oracle"), OBSERVED, "rejection"),
    ],
)
def test_default_method(model, evidence, expected):
    assert default_method(model, evidence=evidence) == expected


@needs_torch
@pytest.mark.parametrize(
    "model",
    [tc.sticky_h0_count_hmm(), in_family(tc.sticky_h0_count_hmm(), "mvr")],
    ids=["library", "mvr"],
)
def test_mvr_constraints_with_observations_use_mvr_ffbs(model):
    assert default_method(model, evidence=OBSERVED) == "mvr_ffbs"


def test_without_torch_mvr_constraints_fall_back_to_rejection(monkeypatch):
    monkeypatch.setattr(query, "_torch_installed", lambda: False)
    model = tc.sticky_h0_count_hmm()  # a library constraint: mvr or oracle
    assert default_method(model, evidence=OBSERVED) == "rejection"


def test_mvr_only_constraints_without_torch_raise(monkeypatch):
    monkeypatch.setattr(query, "_torch_installed", lambda: False)
    model = in_family(tc.sticky_h0_count_hmm(), "mvr")
    with pytest.raises(InvalidInputError, match="no default method"):
        default_method(model, evidence=OBSERVED)


@pytest.mark.parametrize("family", ["pyomo", "toulbar2"])
def test_constraints_no_sampler_takes_raise(family):
    with pytest.raises(InvalidInputError, match="no default method.*'oracle'"):
        sample(tc.sticky_h0_count_hmm(family=family), stop=10)


def test_constrained_bn_raises():
    constraint = FactorOracleConstraint(func=lambda s: True, nodes=["Smoker"])
    model = ConstrainedGraphicalModel(bn_examples.cancer_bn(), constraint)
    with pytest.raises(InvalidInputError, match="constrained DiscreteBayesianNetwork"):
        sample(model)


def test_markov_network_raises():
    with pytest.raises(InvalidInputError, match="samples Bayesian networks"):
        sample(abc_mn())


def test_results_name_the_method():
    hmm = tc.sticky_hmm()
    default = sample(hmm, stop=3, rng=5)
    assert default.method == "forward"
    explicit = sample(hmm, method=default.method, stop=3, rng=5)
    assert explicit.samples == default.samples
    assert explicit.method == "forward"
    chmm = in_family(tc.sticky_h0_count_hmm(), "oracle")
    assert sample(chmm, stop=10, rng=0).method == "rejection"

"""Tests for ``sample(method="forward")`` and ``sample(method="ffbs")``."""

import collections
import itertools
import math

import numpy as np
import pytest

import conin.algorithms.sampling.unconstrained.tests.dbn_examples as dbn_examples
import conin.examples.bayesian_network as bn_examples
import conin.examples.hidden_markov_model as tc
from conin.algorithms.sampling import sample
from conin.algorithms.scoring import log_probability
from conin.constrained_models import ConstrainedGraphicalModel
from conin.exceptions import InvalidInputError
from conin.graphical_models import HiddenMarkovModel
from conin.graphical_models.dynamic_bayesian_network import create_bn_from_dbn
from conin.examples.markov_network import abc_mn
from conin.examples.tests.builders import in_family

NUM_SAMPLES = 20000


def _assert_matches(samples, expected):
    """Total variation of the draws from ``expected`` (``{key: p}``) within 5x its null mean."""
    counts = collections.Counter(samples)
    assert set(counts) <= set(expected)
    n = len(samples)
    tv = 0.5 * sum(abs(counts[k] / n - p) for k, p in expected.items())
    null = 0.5 * sum(
        math.sqrt(2 * p * (1 - p) / (math.pi * n)) for p in expected.values()
    )
    assert tv < 5 * null


def _assignments(states):
    """Every assignment of ``states`` (``{node: [state, ...]}``)."""
    nodes = list(states)
    for values in itertools.product(*(states[n] for n in nodes)):
        yield dict(zip(nodes, values))


def _key(assignment):
    return tuple(sorted(assignment.items(), key=repr))


def test_bn_samples_follow_the_joint_distribution():
    bn = bn_examples.cancer_bn()
    expected = {
        _key(a): math.exp(log_probability(bn, a)) for a in _assignments(bn.states)
    }
    results = sample(bn, method="forward", num_samples=NUM_SAMPLES, rng=0)
    assert results.termination_condition == "completed"
    assert all(list(s.states) == bn.nodes for s in results.samples)
    _assert_matches([_key(s) for s in results.states], expected)


def test_dbn_samples_follow_the_unrolled_distribution():
    dbn = dbn_examples.create_ddbn0()
    bn = create_bn_from_dbn(dbn=dbn, start=0, stop=1)
    expected = {}
    for a in _assignments(bn.states):
        p = math.exp(log_probability(bn, a))
        if p > 0:
            expected[_key(a)] = p
    results = sample(dbn, method="forward", num_samples=NUM_SAMPLES, rng=1)
    assert all(set(s) == set(bn.nodes) for s in results.states)
    _assert_matches([_key(s) for s in results.states], expected)


def test_dbn_with_cpds_keyed_by_parent_state():
    # DBNSampler failed with KeyError on this example's CPDs.
    import conin.examples.dynamic_bayesian_network as dbn_models

    dbn = dbn_models.weather_dbn()
    (states,) = sample(dbn, method="forward", stop=2, rng=0).states
    assert set(states) == {(n, t) for n in "HOTW" for t in range(3)}


def test_dbn_stop():
    dbn = dbn_examples.create_ddbn0()
    (states,) = sample(dbn, method="forward", stop=4, rng=0).states
    assert ("A", 4) in states and ("A", 5) not in states
    # The default stop is 1, as for map_query.
    (states,) = sample(dbn, method="forward", rng=0).states
    assert max(k[1] for k in states if isinstance(k, tuple)) == 1


def test_hmm_samples_follow_the_joint_distribution():
    hmm = tc.sticky_hmm()
    T = 3
    expected = {}
    for hidden in itertools.product(hmm.hidden_states, repeat=T):
        for observed in itertools.product(hmm.observable_states, repeat=T):
            lp = log_probability(hmm, list(hidden), observed=list(observed))
            expected[(hidden, observed)] = math.exp(lp)
    results = sample(hmm, method="forward", stop=T - 1, num_samples=NUM_SAMPLES, rng=2)
    _assert_matches(
        [(tuple(s.states), tuple(s.observed)) for s in results.samples], expected
    )


def test_ffbs_samples_follow_the_posterior():
    hmm = tc.sticky_hmm()
    observed = ["o0", "o1", "o1", "o0"]
    weights = {
        h: math.exp(log_probability(hmm, list(h), observed=observed))
        for h in itertools.product(hmm.hidden_states, repeat=len(observed))
    }
    total = sum(weights.values())
    expected = {h: w / total for h, w in weights.items()}
    results = sample(
        hmm, method="ffbs", evidence=observed, num_samples=NUM_SAMPLES, rng=3
    )
    assert all(s.observed is None for s in results.samples)
    _assert_matches([tuple(s) for s in results.states], expected)


def test_ffbs_conditions_on_the_observations():
    # Each state emits one symbol only, so the observations fix the path.
    hmm = HiddenMarkovModel(
        start_probs={"x": 0.5, "y": 0.5},
        transition_probs={(a, b): 0.5 for a in "xy" for b in "xy"},
        emission_probs={("x", "a"): 1.0, ("y", "b"): 1.0},
    )
    results = sample(hmm, method="ffbs", evidence=["a", "b", "b", "a"], rng=0)
    assert results.states == [["x", "y", "y", "x"]]


def test_ffbs_dict_observations_and_stop():
    hmm = tc.sticky_hmm()
    observed = {0: "o0", 1: "o1", 2: "o1"}
    (states,) = sample(hmm, method="ffbs", evidence=observed, rng=0).states
    assert list(states) == [0, 1, 2]
    (states,) = sample(
        hmm, method="ffbs", evidence=list(observed.values()), stop=1
    ).states
    assert len(states) == 2


def test_ffbs_observations_of_probability_zero_are_infeasible():
    hmm = HiddenMarkovModel(
        start_probs={"x": 1.0, "y": 0.0},
        transition_probs={("x", "x"): 1.0, ("y", "y"): 1.0},
        emission_probs={("x", "a"): 1.0, ("y", "b"): 1.0},
    )
    results = sample(hmm, method="ffbs", evidence=["a", "b"], num_samples=3)
    assert results.termination_condition == "infeasible"
    assert results.samples == ()
    assert "probability zero" in results.termination_message


@pytest.mark.parametrize("method", ["forward", "ffbs"])
def test_same_seed_same_samples_and_generator_streams(method):
    hmm = tc.three_state_hmm()
    args = dict(stop=6) if method == "forward" else dict(evidence=["o0", "o1"] * 3)
    np.random.seed(0)
    state = np.random.get_state()[1].copy()
    first = sample(hmm, method=method, num_samples=4, rng=7, **args).samples
    assert sample(hmm, method=method, num_samples=4, rng=7, **args).samples == first
    rng = np.random.default_rng(7)
    assert (
        sample(hmm, method=method, num_samples=2, rng=rng, **args).samples == first[:2]
    )
    assert (
        sample(hmm, method=method, num_samples=2, rng=rng, **args).samples == first[2:]
    )
    # The global NumPy random state is neither used nor changed.
    assert (np.random.get_state()[1] == state).all()


def test_forward_does_not_ignore_constraints():
    chmm = in_family(tc.sticky_h0_count_hmm(), "oracle")
    with pytest.raises(InvalidInputError, match="without constraints"):
        sample(chmm, method="forward", stop=4)


def test_unconstrained_model_samples_like_the_bare_model():
    hmm = tc.three_state_hmm()
    expected = sample(hmm, method="forward", stop=9, rng=4).samples
    cmodel = ConstrainedGraphicalModel(hmm)
    assert sample(cmodel, method="forward", stop=9, rng=4).samples == expected


@pytest.mark.parametrize(
    "model, kwargs, error, match",
    [
        (tc.sticky_hmm(), {}, InvalidInputError, "needs stop"),
        (tc.sticky_hmm(), {"stop": -1}, InvalidInputError, "non-negative"),
        (tc.sticky_hmm(), {"stop": 1.5}, InvalidInputError, "non-negative int"),
        (
            tc.sticky_hmm(),
            {"stop": 2, "num_samples": 0},
            InvalidInputError,
            "at least 1",
        ),
        (tc.sticky_hmm(), {"stop": 2, "evidence": ["o0"]}, InvalidInputError, "ffbs"),
        (abc_mn(), {}, InvalidInputError, "samples Bayesian networks"),
        (tc.sticky_hmm(), {"stop": 2, "bogus": 1}, TypeError, "Unexpected options"),
        (
            tc.sticky_hmm(),
            {"stop": 2, "rng": None, "max_failures": 3},
            TypeError,
            "max_failures",
        ),
    ],
)
def test_forward_rejects_bad_arguments(model, kwargs, error, match):
    with pytest.raises(error, match=match):
        sample(model, method="forward", **kwargs)


def test_bn_evidence_is_not_implemented_yet():
    with pytest.raises(NotImplementedError, match="evidence"):
        sample(bn_examples.cancer_bn(), method="forward", evidence={"Smoker": 1})


def test_ffbs_needs_observations():
    with pytest.raises(InvalidInputError, match="needs the observations"):
        sample(tc.sticky_hmm(), method="ffbs", stop=3)


def test_unknown_method():
    with pytest.raises(InvalidInputError, match="Unsupported sampling method"):
        sample(tc.sticky_hmm(), method="gibbs", stop=3)


@pytest.mark.parametrize("method", ["ffbs", "rejection"])
def test_unknown_observation(method):
    with pytest.raises(InvalidInputError, match="Unknown observable state 'zz'"):
        sample(tc.sticky_hmm(), method=method, evidence=["o0", "zz"])


def test_options_object():
    from conin.options import ForwardSampleOptions

    options = ForwardSampleOptions(rng=1)
    expected = sample(tc.sticky_hmm(), method="forward", stop=2, rng=1).samples
    results = sample(tc.sticky_hmm(), method="forward", stop=2, options=options)
    assert results.samples == expected

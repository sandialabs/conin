"""Tests for conin.algorithms.sampling.oracle.rejection_sample_hidden."""

import collections
import importlib
import itertools
import math

import numpy as np
import pytest

import conin.examples.hidden_markov_model as hex_
from conin.algorithms.feasibility import is_feasible
from conin.algorithms.scoring import log_probability
from conin.constrained_models import ConstrainedGraphicalModel
from conin.graphical_models import HiddenMarkovModel
from conin.constraints import OracleConstraint, pyomo_constraint_fn
from conin.examples.markov_network import ABC
from conin.exceptions import InvalidInputError
from conin.algorithms.sampling.oracle import rejection_sample_hidden
from conin.algorithms.sampling.unconstrained import generate_hidden

rejection_module = importlib.import_module(
    "conin.algorithms.sampling.oracle.rejection_hmm"
)


def _at_least_one(state):
    return OracleConstraint(
        func=lambda states: any(v == state for v in states.values()),
        name=f"at_least_one_{state}",
    )


def test_bare_hmm_draws_like_generate_hidden():
    hmm = hex_.create_hmm1()
    assert rejection_sample_hidden(hmm, 7, rng=3) == generate_hidden(hmm, 7, rng=3)


def test_unconstrained_cmodel_draws_like_generate_hidden():
    hmm = hex_.create_hmm1()
    expected = generate_hidden(hmm, 6, rng=5)
    assert rejection_sample_hidden(ConstrainedGraphicalModel(hmm), 6, rng=5) == expected


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_samples_are_feasible(seed):
    chmm = ConstrainedGraphicalModel(hex_.create_hmm1(), _at_least_one("h0"))
    hidden = rejection_sample_hidden(chmm, 4, rng=seed)
    assert len(hidden) == 4
    assert set(hidden) <= {"h0", "h1"}
    assert "h0" in hidden
    assert is_feasible(chmm, hidden)


def test_example_oracle_constraints_are_satisfied():
    chmm = hex_.create_chmm1_oracle()
    hidden = rejection_sample_hidden(chmm, 15, rng=0)
    assert 9 < hidden.count("h0") < 13
    assert is_feasible(chmm, hidden)


def test_zero_time_steps_gives_an_empty_sequence():
    assert rejection_sample_hidden(hex_.create_hmm1(), 0) == []


def test_infeasible_constraints_raise_after_max_failures():
    impossible = OracleConstraint(func=lambda states: False, name="never")
    chmm = ConstrainedGraphicalModel(hex_.create_hmm1(), impossible)
    with pytest.raises(RuntimeError, match="6 samples were rejected"):
        rejection_sample_hidden(chmm, 3, max_failures=5)


@pytest.mark.parametrize("max_failures", [0, 1, 5])
def test_every_drawn_sample_is_checked(monkeypatch, max_failures):
    # One more sample used to be drawn after the last rejection and never
    # checked (it still advanced the random state).
    drawn = []
    draw = rejection_module._hidden_indices

    def recording_draw(*args):
        drawn.append(draw(*args))
        return drawn[-1]

    monkeypatch.setattr(rejection_module, "_hidden_indices", recording_draw)
    checked = []

    def never(states):
        checked.append(list(states))
        return False

    chmm = ConstrainedGraphicalModel(
        hex_.create_hmm1(), OracleConstraint(func=never, name="never")
    )
    with pytest.raises(RuntimeError):
        rejection_sample_hidden(chmm, 3, max_failures=max_failures)
    assert len(checked) == max_failures + 1
    assert len(drawn) == max_failures + 1


@pytest.mark.parametrize("hmm", [ABC().pgm, "hmm", None])
def test_rejects_models_that_are_not_hmms(hmm):
    with pytest.raises(TypeError, match="expects a HiddenMarkovModel"):
        rejection_sample_hidden(hmm, 3)


def test_rejects_a_constrained_model_of_another_type():
    with pytest.raises(TypeError, match="expects a HiddenMarkovModel"):
        rejection_sample_hidden(ConstrainedGraphicalModel(ABC().pgm), 3)


def test_rejects_constraints_without_an_oracle_representation():
    @pyomo_constraint_fn()
    def noop(M, D):
        return M

    chmm = ConstrainedGraphicalModel(hex_.create_hmm1(), noop)
    with pytest.raises(InvalidInputError, match="'oracle'"):
        rejection_sample_hidden(chmm, 3)


def test_rejects_negative_time_steps():
    chmm = ConstrainedGraphicalModel(hex_.create_hmm1(), _at_least_one("h0"))
    with pytest.raises(InvalidInputError, match="non-negative"):
        rejection_sample_hidden(chmm, -1)


# ---------------------------------------------------------------------
# _rejection_sample_posterior (the E-step of mcem)
# ---------------------------------------------------------------------

NUM_POSTERIOR_SAMPLES = 20000


def _exact_posterior(cmodel, observed):
    """``{hidden: P(hidden | observed, constraints)}`` by enumeration."""
    hmm = cmodel.model
    weights = {}
    for hidden in itertools.product(hmm.hidden_states, repeat=len(observed)):
        if cmodel.constraints and not is_feasible(cmodel, list(hidden)):
            continue
        weights[hidden] = math.exp(
            log_probability(hmm, list(hidden), observed=observed)
        )
    total = sum(weights.values())
    return {h: w / total for h, w in weights.items() if w > 0}


@pytest.mark.parametrize(
    "constraints, observed",
    [
        ([], ["o0", "o1", "o1", "o0"]),
        ([_at_least_one("h1")], ["o0", "o0", "o0", "o0"]),
        ([_at_least_one("h0"), _at_least_one("h1")], ["o1", "o0", "o1"]),
    ],
    ids=["unconstrained", "at-least-one-h1", "both-states"],
)
def test_posterior_samples_match_enumeration(constraints, observed):
    cmodel = ConstrainedGraphicalModel(hex_.create_hmm1(), constraints)
    expected = _exact_posterior(cmodel, observed)
    rng = np.random.default_rng(0)
    counts = collections.Counter(
        tuple(rejection_module._rejection_sample_posterior(cmodel, observed, rng=rng))
        for _ in range(NUM_POSTERIOR_SAMPLES)
    )
    assert set(counts) <= set(expected)
    tv = 0.5 * sum(
        abs(counts[h] / NUM_POSTERIOR_SAMPLES - p) for h, p in expected.items()
    )
    # The mean distance of a correct sample from its distribution, times 5.
    null_tv = 0.5 * sum(
        math.sqrt(2 * p * (1 - p) / (math.pi * NUM_POSTERIOR_SAMPLES))
        for p in expected.values()
    )
    assert tv < 5 * null_tv


def test_posterior_conditions_on_the_observations():
    # Each state emits one symbol only, so the observations fix the path.
    hmm = HiddenMarkovModel(
        start_probs={"x": 0.5, "y": 0.5},
        transition_probs={(a, b): 0.5 for a in "xy" for b in "xy"},
        emission_probs={("x", "a"): 1.0, ("y", "b"): 1.0},
    )
    cmodel = ConstrainedGraphicalModel(hmm)
    sample = rejection_module._rejection_sample_posterior(
        cmodel, ["a", "b", "b", "a"], rng=0
    )
    assert sample == ["x", "y", "y", "x"]


@pytest.mark.parametrize(
    "observed, match",
    [
        (["o0", "o9"], "Unknown observable state 'o9'"),
    ],
)
def test_posterior_unknown_observation(observed, match):
    cmodel = ConstrainedGraphicalModel(hex_.create_hmm1())
    with pytest.raises(InvalidInputError, match=match):
        rejection_module._rejection_sample_posterior(cmodel, observed, rng=0)


def test_posterior_observations_of_probability_zero():
    hmm = HiddenMarkovModel(
        start_probs={"x": 1.0, "y": 0.0},
        transition_probs={("x", "x"): 1.0, ("y", "y"): 1.0},
        emission_probs={("x", "a"): 1.0, ("y", "b"): 1.0},
    )
    with pytest.raises(InvalidInputError, match="probability zero"):
        rejection_module._rejection_sample_posterior(
            ConstrainedGraphicalModel(hmm), ["a", "b"], rng=0
        )


def test_posterior_gives_up():
    # h0 never appears in the posterior of an observation only h1 can emit.
    hmm = HiddenMarkovModel(
        start_probs={"h0": 0.5, "h1": 0.5},
        transition_probs={(a, b): 0.5 for a in ("h0", "h1") for b in ("h0", "h1")},
        emission_probs={("h0", "o0"): 1.0, ("h1", "o1"): 1.0},
    )
    cmodel = ConstrainedGraphicalModel(hmm, [_at_least_one("h0")])
    with pytest.raises(RuntimeError, match="11 samples were rejected"):
        rejection_module._rejection_sample_posterior(
            cmodel, ["o1", "o1"], max_failures=10, rng=0
        )

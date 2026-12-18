"""Tests for conin.algorithms.sampling.oracle.rejection_sample_hidden."""

import collections
import importlib
import itertools
import math

import numpy as np
import munch
import pytest

import conin.examples.hidden_markov_model as hex_
from conin import InvalidInputError
from conin.algorithms.feasibility import is_feasible
from conin.algorithms.sampling.oracle import rejection_sample_hidden
from conin.algorithms.sampling.unconstrained import (
    generate_hidden,
    generate_observed_from_hidden,
)
import conin.examples.hidden_markov_model as tc
from conin.algorithms.scoring import log_probability
from conin.constrained_models import ConstrainedGraphicalModel
from conin.graphical_models import HiddenMarkovModel
from conin.constraints import OracleConstraint, pyomo_constraint_fn
from conin.examples.markov_network import abc_mn
from conin.util import try_import
from conin.constraints.library import state_count
from conin.examples.tests.builders import in_family

rejection_module = importlib.import_module(
    "conin.algorithms.sampling.oracle.rejection_hmm"
)


def _at_least_one(state):
    return OracleConstraint(
        func=lambda states: any(v == state for v in states.values()),
        name=f"at_least_one_{state}",
    )


def test_bare_hmm_draws_like_generate_hidden():
    hmm = hex_.sticky_hmm()
    assert rejection_sample_hidden(hmm, 7, rng=3) == generate_hidden(hmm, 7, rng=3)


def test_unconstrained_cmodel_draws_like_generate_hidden():
    hmm = hex_.sticky_hmm()
    expected = generate_hidden(hmm, 6, rng=5)
    assert rejection_sample_hidden(ConstrainedGraphicalModel(hmm), 6, rng=5) == expected


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_samples_are_feasible(seed):
    chmm = ConstrainedGraphicalModel(hex_.sticky_hmm(), _at_least_one("h0"))
    hidden = rejection_sample_hidden(chmm, 4, rng=seed)
    assert len(hidden) == 4
    assert set(hidden) <= {"h0", "h1"}
    assert "h0" in hidden
    assert is_feasible(chmm, hidden)


def test_example_oracle_constraints_are_satisfied():
    chmm = in_family(hex_.sticky_h0_count_hmm(), "oracle")
    hidden = rejection_sample_hidden(chmm, 15, rng=0)
    assert 9 < hidden.count("h0") < 13
    assert is_feasible(chmm, hidden)


def test_zero_time_steps_gives_an_empty_sequence():
    assert rejection_sample_hidden(hex_.sticky_hmm(), 0) == []


def test_infeasible_constraints_raise_after_max_failures():
    impossible = OracleConstraint(func=lambda states: False, name="never")
    chmm = ConstrainedGraphicalModel(hex_.sticky_hmm(), impossible)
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
        hex_.sticky_hmm(), OracleConstraint(func=never, name="never")
    )
    with pytest.raises(RuntimeError):
        rejection_sample_hidden(chmm, 3, max_failures=max_failures)
    assert len(checked) == max_failures + 1
    assert len(drawn) == max_failures + 1


@pytest.mark.parametrize("hmm", [abc_mn(), "hmm", None])
def test_rejects_models_that_are_not_hmms(hmm):
    with pytest.raises(TypeError, match="expects a HiddenMarkovModel"):
        rejection_sample_hidden(hmm, 3)


def test_rejects_a_constrained_model_of_another_type():
    with pytest.raises(TypeError, match="expects a HiddenMarkovModel"):
        rejection_sample_hidden(ConstrainedGraphicalModel(abc_mn()), 3)


def test_rejects_constraints_without_an_oracle_representation():
    @pyomo_constraint_fn()
    def noop(M, D):
        return M

    chmm = ConstrainedGraphicalModel(hex_.sticky_hmm(), noop)
    with pytest.raises(InvalidInputError, match="'oracle'"):
        rejection_sample_hidden(chmm, 3)


def test_rejects_negative_time_steps():
    chmm = ConstrainedGraphicalModel(hex_.sticky_hmm(), _at_least_one("h0"))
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
    cmodel = ConstrainedGraphicalModel(hex_.sticky_hmm(), constraints)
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
    cmodel = ConstrainedGraphicalModel(hex_.sticky_hmm())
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


with try_import() as smoek_available:
    from conin import smoek_constraint_fn


needs_smoek = pytest.mark.skipif(not smoek_available, reason="smoek not installed")


def _reference_is_feasible(cmodel, seq):
    """Reference check: every constraint on the external labels of ``seq``."""
    h2e = cmodel.model.hidden_states
    return all(c({t: h2e[h] for t, h in enumerate(seq)}) for c in cmodel.constraints)


def _two_h1():
    @smoek_constraint_fn
    def two_h1(model, data):
        return sum(model.V("H", t, "h1") for t in data.T) >= 2

    return two_h1


@needs_smoek
def test_rejection_sampling_with_smoek_constraints():
    cmodel = ConstrainedGraphicalModel(tc.sticky_hmm(), _two_h1())
    for seed in range(5):
        assert rejection_sample_hidden(cmodel, 6, rng=seed).count("h1") >= 2


def _reference_generate_hidden(cmodel, time_steps, rng, max_failures=1000):
    """Reference rejection sampler: resample until every constraint holds."""
    hmm = cmodel.model
    h2i = hmm.representation("matvec").hidden_to_internal
    hidden = [h2i[h] for h in generate_hidden(hmm, time_steps, rng=rng)]
    ctr = 0
    while not _reference_is_feasible(cmodel, hidden):
        hidden = [h2i[h] for h in generate_hidden(hmm, time_steps, rng=rng)]
        ctr += 1
        if ctr > max_failures:
            raise RuntimeError("failed")
    return [cmodel.model.hidden_states[h] for h in hidden]


@pytest.mark.parametrize("seed", [0, 3, 11])
def test_rejection_sampling_matches_the_reference(seed):
    cmodel = in_family(tc.sticky_h0_count_hmm(), "oracle")
    rng = np.random.default_rng(seed)
    expected = [_reference_generate_hidden(cmodel, 20, rng) for _ in range(3)]
    rng = np.random.default_rng(seed)
    new = [rejection_sample_hidden(cmodel, 20, rng=rng) for _ in range(3)]
    assert new == expected


def test_rejection_sampling_bare_hmm_is_unconstrained_sampling():
    hmm = tc.sticky_hmm()
    expected = generate_hidden(hmm, 12, rng=5)
    assert rejection_sample_hidden(hmm, 12, rng=5) == expected
    assert (
        rejection_sample_hidden(ConstrainedGraphicalModel(hmm), 12, rng=5) == expected
    )


def test_rejection_sampling_gives_up_after_max_failures():
    never = OracleConstraint(func=lambda states: False)
    cmodel = ConstrainedGraphicalModel(tc.sticky_hmm(), never)
    with pytest.raises(RuntimeError, match="4 samples were rejected"):
        rejection_sample_hidden(cmodel, 5, max_failures=3)


def test_rejection_sampling_rejects_other_families():
    with pytest.raises(InvalidInputError):
        rejection_sample_hidden(tc.sticky_h0_count_hmm(family="pyomo"), 5)
    with pytest.raises(InvalidInputError):
        rejection_sample_hidden(in_family(tc.sticky_h0_count_hmm(), "recursive"), 5)
    with pytest.raises(TypeError):
        rejection_sample_hidden("not a model", 5)


@pyomo_constraint_fn()
def pyomo_c(model):
    pass


def test_hmm_rejection_sampling_requires_oracle_family():
    hmm = tc.sticky_hmm()
    oc = OracleConstraint(func=lambda s: True)
    assert rejection_sample_hidden(ConstrainedGraphicalModel(hmm, oc), 3)
    with pytest.raises(InvalidInputError):
        rejection_sample_hidden(ConstrainedGraphicalModel(hmm, pyomo_c), 3)


class Test_Oracle_Sampling:
    T = 25

    def test_same_seed_same_sequence(self):
        chmm = in_family(tc.sticky_h0_count_hmm(), "oracle")
        seq1 = generate_hidden(chmm.model, 10, rng=42)
        seq2 = generate_hidden(chmm.model, 10, rng=42)
        assert seq1 == seq2

    def test_generate(self):
        cpgm = in_family(tc.sticky_h0_count_hmm(), "oracle")
        observed = generate_observed_from_hidden(
            cpgm.model,
            [
                "h0",
                "h0",
                "h0",
                "h0",
                "h0",
                "h0",
                "h0",
                "h0",
                "h0",
                "h0",
                "h0",
            ],
        )
        assert len(observed) == 11
        T = 25
        observed2 = _generate_observed(cpgm, T)
        assert len(observed2) == T

        with pytest.raises(InvalidInputError):
            _generate_observed(cpgm, -1)

    def test_generate_hidden_length(self):
        chmm = in_family(tc.sticky_h0_count_hmm(), "oracle")
        assert len(rejection_sample_hidden(chmm, self.T)) == self.T
        with pytest.raises(InvalidInputError):
            rejection_sample_hidden(chmm, -1)

    def test_generate_hidden_output(self):
        chmm = in_family(tc.sticky_h0_count_hmm(), "oracle")
        for h in rejection_sample_hidden(chmm, self.T):
            assert h in {"h0", "h1"}

    def test_generate_hidden_constraint(self):
        chmm = in_family(tc.sticky_h0_count_hmm(), "oracle")
        assert is_feasible(chmm, rejection_sample_hidden(chmm, self.T))

    def test_generate_hidden_negative_time_steps(self):
        chmm = in_family(tc.sticky_h0_count_hmm(), "oracle")
        with pytest.raises(InvalidInputError):
            rejection_sample_hidden(chmm, -1)

    def test_generate_observed_from_hidden_length(self):
        chmm = in_family(tc.sticky_h0_count_hmm(), "oracle")
        hidden = rejection_sample_hidden(chmm, self.T)
        assert len(generate_observed_from_hidden(chmm.model, hidden)) == self.T

    def test_generate_observed_from_hidden_output(self):
        chmm = in_family(tc.sticky_h0_count_hmm(), "oracle")
        hidden = rejection_sample_hidden(chmm, self.T)
        for o in generate_observed_from_hidden(chmm.model, hidden):
            assert o in {"o0", "o1"}

    def test_generate_observed_length(self):
        chmm = in_family(tc.sticky_h0_count_hmm(), "oracle")
        assert len(_generate_observed(chmm, self.T)) == self.T
        with pytest.raises(InvalidInputError):
            _generate_observed(chmm, -1)

    def test_generate_observed_output(self):
        chmm = in_family(tc.sticky_h0_count_hmm(), "oracle")
        for h in _generate_observed(chmm, self.T):
            assert h in {"o0", "o1"}

    def test_generate_observed_negative_time_steps(self):
        chmm = in_family(tc.sticky_h0_count_hmm(), "oracle")
        with pytest.raises(InvalidInputError):
            _generate_observed(chmm, -1)


def _generate_observed(chmm, T):
    return generate_observed_from_hidden(chmm.model, rejection_sample_hidden(chmm, T))


def _count_h0_at_most(data_key):
    """A 2-argument predicate: at most ``data[data_key]`` "h0" states."""
    return (
        lambda states, data: sum(v == "h0" for v in states.values()) <= data[data_key]
    )


def test_rejection_sampling_sees_the_application_data():
    constraint = OracleConstraint(func=_count_h0_at_most("k"))
    cmodel = ConstrainedGraphicalModel(
        hex_.sticky_hmm(), constraint, data=munch.Munch(k=2)
    )
    assert rejection_sample_hidden(cmodel, 6, rng=1).count("h0") <= 2


def _num_zeros_hmm():
    p_stay, p_err = 0.6, 0.3
    return HiddenMarkovModel(
        start_probs={0: 0.5, 1: 0.5},
        transition_probs={
            (0, 0): p_stay,
            (0, 1): 1 - p_stay,
            (1, 0): 1 - p_stay,
            (1, 1): p_stay,
        },
        emission_probs={
            (0, 0): 1 - p_err,
            (0, 1): p_err,
            (1, 0): p_err,
            (1, 1): 1 - p_err,
        },
    )


def test_integer_states_oracle_sampling():
    hmm = _num_zeros_hmm()
    chmm = ConstrainedGraphicalModel(hmm, state_count(0, exactly=10).to("oracle"))
    rng = np.random.default_rng(1)
    for _ in range(5):
        hidden = rejection_sample_hidden(chmm, 20, rng=rng)
        assert len(hidden) == 20 and hidden.count(0) == 10
        assert is_feasible(chmm, hidden)
        observed = generate_observed_from_hidden(chmm.model, hidden, rng=rng)
        assert len(observed) == 20

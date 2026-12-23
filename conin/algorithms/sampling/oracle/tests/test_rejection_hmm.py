"""Tests for ``sample(method="rejection")`` on HMMs and the posterior sampler of mcem."""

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
from conin.algorithms.sampling import sample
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


def _hidden(model, time_steps, **options):
    """One rejection sample of ``time_steps`` hidden states (its ``states``, a list)."""
    results = sample(model, method="rejection", stop=time_steps - 1, **options)
    assert results.termination_condition == "completed", results
    return list(results.samples[0].states)


def _forward_hidden(hmm, time_steps, rng):
    """One forward sample's hidden states."""
    results = sample(hmm, method="forward", stop=time_steps - 1, rng=rng)
    return list(results.samples[0].states)


def _at_least_one(state):
    return OracleConstraint(
        func=lambda states: any(v == state for v in states.values()),
        name=f"at_least_one_{state}",
    )


def test_bare_hmm_draws_like_forward_sampling():
    hmm = hex_.sticky_hmm()
    assert _hidden(hmm, 7, rng=3) == _forward_hidden(hmm, 7, rng=3)


def test_unconstrained_cmodel_draws_like_forward_sampling():
    hmm = hex_.sticky_hmm()
    expected = _forward_hidden(hmm, 6, rng=5)
    assert _hidden(ConstrainedGraphicalModel(hmm), 6, rng=5) == expected


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_samples_are_feasible(seed):
    chmm = ConstrainedGraphicalModel(hex_.sticky_hmm(), _at_least_one("h0"))
    hidden = _hidden(chmm, 4, rng=seed)
    assert len(hidden) == 4
    assert set(hidden) <= {"h0", "h1"}
    assert "h0" in hidden
    assert is_feasible(chmm, hidden)


def test_example_oracle_constraints_are_satisfied():
    chmm = in_family(hex_.sticky_h0_count_hmm(), "oracle")
    hidden = _hidden(chmm, 15, rng=0)
    assert 9 < hidden.count("h0") < 13
    assert is_feasible(chmm, hidden)


def test_one_time_step():
    assert len(_hidden(hex_.sticky_hmm(), 1)) == 1


def test_infeasible_constraints_stop_at_max_failures():
    impossible = OracleConstraint(func=lambda states: False, name="never")
    chmm = ConstrainedGraphicalModel(hex_.sticky_hmm(), impossible)
    results = sample(chmm, method="rejection", stop=2, max_failures=5)
    assert results.termination_condition == "max_iterations"
    assert results.status == "aborted"
    assert results.samples == ()
    assert "after 6 rejected draws" in results.termination_message


def test_samples_accepted_before_the_limit_are_kept():
    # Accept the first two draws, reject every later one.
    calls = []

    def first_two(states):
        calls.append(1)
        return len(calls) <= 2

    chmm = ConstrainedGraphicalModel(
        hex_.sticky_hmm(), OracleConstraint(func=first_two, name="first_two")
    )
    results = sample(chmm, method="rejection", stop=2, num_samples=5, max_failures=3)
    assert results.termination_condition == "max_iterations"
    assert len(results.samples) == 2
    assert results.num_requested == 5
    assert "2 of the 5 samples" in results.termination_message
    assert "(6 draws in all)" in results.termination_message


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
    results = sample(chmm, method="rejection", stop=2, max_failures=max_failures)
    assert results.termination_condition == "max_iterations"
    assert len(checked) == max_failures + 1
    assert len(drawn) == max_failures + 1


@pytest.mark.parametrize("model", ["hmm", None])
def test_rejects_objects_that_are_not_models(model):
    with pytest.raises(TypeError):
        sample(model, method="rejection", stop=2)


@pytest.mark.parametrize("model", [abc_mn(), ConstrainedGraphicalModel(abc_mn())])
def test_rejects_models_that_are_not_hmms(model):
    with pytest.raises(InvalidInputError, match="samples hidden Markov models"):
        sample(model, method="rejection", stop=2)


def test_rejects_constraints_without_an_oracle_representation():
    @pyomo_constraint_fn()
    def noop(M, D):
        return M

    chmm = ConstrainedGraphicalModel(hex_.sticky_hmm(), noop)
    with pytest.raises(InvalidInputError, match="'oracle'"):
        _hidden(chmm, 3)


def test_rejects_a_negative_stop():
    chmm = ConstrainedGraphicalModel(hex_.sticky_hmm(), _at_least_one("h0"))
    with pytest.raises(InvalidInputError, match="non-negative"):
        sample(chmm, method="rejection", stop=-1)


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
        assert _hidden(cmodel, 6, rng=seed).count("h1") >= 2


def _reference_generate_hidden(cmodel, time_steps, rng, max_failures=1000):
    """Reference rejection sampler: resample until every constraint holds."""
    repn = cmodel.model.representation("matvec")
    start, transition = repn.start_vec.tolist(), repn.transition_mat.tolist()

    def draw():
        return rejection_module._hidden_indices(start, transition, time_steps, rng)

    hidden = draw()
    ctr = 0
    while not _reference_is_feasible(cmodel, hidden):
        hidden = draw()
        ctr += 1
        if ctr > max_failures:
            raise RuntimeError("failed")
    return [cmodel.model.hidden_states[h] for h in hidden]


@pytest.mark.parametrize("seed", [0, 3, 11])
def test_rejection_sampling_matches_the_reference(seed):
    # The observations of a sample are drawn after its hidden states are
    # accepted, so one sample at a time follows the reference.
    cmodel = in_family(tc.sticky_h0_count_hmm(), "oracle")
    expected = _reference_generate_hidden(cmodel, 20, np.random.default_rng(seed))
    assert _hidden(cmodel, 20, rng=np.random.default_rng(seed)) == expected


def test_rejection_sampling_rejects_other_families():
    with pytest.raises(InvalidInputError):
        _hidden(tc.sticky_h0_count_hmm(family="pyomo"), 5)
    with pytest.raises(InvalidInputError):
        _hidden(in_family(tc.sticky_h0_count_hmm(), "recursive"), 5)


@pyomo_constraint_fn()
def pyomo_c(model):
    pass


def test_hmm_rejection_sampling_requires_oracle_family():
    hmm = tc.sticky_hmm()
    oc = OracleConstraint(func=lambda s: True)
    assert _hidden(ConstrainedGraphicalModel(hmm, oc), 3)
    with pytest.raises(InvalidInputError):
        _hidden(ConstrainedGraphicalModel(hmm, pyomo_c), 3)


class Test_Oracle_Sampling:
    T = 25

    def test_same_seed_same_samples(self):
        chmm = in_family(tc.sticky_h0_count_hmm(), "oracle")
        first = sample(chmm, method="rejection", stop=self.T - 1, rng=42).samples
        again = sample(chmm, method="rejection", stop=self.T - 1, rng=42).samples
        assert again == first

    def test_samples(self):
        chmm = in_family(tc.sticky_h0_count_hmm(), "oracle")
        results = sample(chmm, method="rejection", stop=self.T - 1, num_samples=3)
        assert results.termination_condition == "completed"
        for s in results.samples:
            assert len(s.states) == len(s.observed) == self.T
            assert set(s.states) <= {"h0", "h1"}
            assert set(s.observed) <= {"o0", "o1"}
            assert is_feasible(chmm, list(s.states))

    def test_given_observations(self):
        chmm = in_family(tc.sticky_h0_count_hmm(), "oracle")
        observed = ["o0"] * 11
        results = sample(chmm, method="rejection", evidence=observed, num_samples=3)
        for s in results.samples:
            assert s.observed is None
            assert is_feasible(chmm, list(s.states))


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
    assert _hidden(cmodel, 6, rng=1).count("h0") <= 2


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
    results = sample(chmm, method="rejection", stop=19, num_samples=5, rng=1)
    for s in results.samples:
        hidden = list(s.states)
        assert len(hidden) == 20 and hidden.count(0) == 10
        assert is_feasible(chmm, hidden)
        assert len(s.observed) == 20

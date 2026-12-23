import numpy as np
import pytest

from conin.algorithms import learning
from conin.graphical_models import HiddenMarkovModel
from conin.algorithms.learning.results import LearningResults
from conin.exceptions import InvalidInputError
from conin.algorithms.sampling.oracle import rejection_sample_hidden
from conin.algorithms.sampling.unconstrained import generate_observed_from_hidden
from conin.algorithms.scoring import log_probability
import math
import munch
from conin.examples.tests.builders import in_family


def test_add_unknowns():
    assert learning.add_unknowns([[0, 0, 1], [2], [0, 1, 3], [4]]) == [
        [0, 0, 1],
        ["__UNKNOWN__"],
        [0, 1, "__UNKNOWN__"],
        ["__UNKNOWN__"],
    ]
    assert learning.add_unknowns([[0, 0, 1], [2], [0, 1, 3], [4]], num=2) == [
        [0, 0, "__UNKNOWN__"],
        ["__UNKNOWN__"],
        [0, "__UNKNOWN__", "__UNKNOWN__"],
        ["__UNKNOWN__"],
    ]
    assert learning.add_unknowns([[0, 0, 1], [2], [0, 1, 3], [4]], token="test") == [
        [0, 0, 1],
        ["test"],
        [0, 1, "test"],
        ["test"],
    ]


def test_add_unknowns_all_seen():
    # When every value appears more than num times, nothing is replaced.
    data = [["a", "b"], ["a", "b"]]
    result = learning.add_unknowns(data)
    assert result == [["a", "b"], ["a", "b"]]


def test_add_unknowns_empty_sublists():
    # Empty inner lists should not cause errors and should be passed through.
    result = learning.add_unknowns([[], []])
    assert result == [[], []]


def test_add_unknowns_mutates_input():
    # add_unknowns mutates and returns the same list object.
    data = [["x"], ["y"]]
    result = learning.add_unknowns(data)
    assert result is data


def test_convert_to_simulations():
    hidden = ["h0", "h1"]
    observed = ["o0", "o1"]
    sim = learning.convert_to_simulations(
        hidden_list=[hidden, hidden], observed_list=[observed, observed]
    )
    assert sim[0].hidden == hidden
    assert sim[0].observed == observed
    assert sim[0].index == 0
    assert sim[1].hidden == hidden
    assert sim[1].observed == observed
    assert sim[1].index == 1


def test_supervised_learning():
    eps = 0
    hidden_states = ["h0", "h1"]
    observable_states = ["o0", "o1"]

    hidden = [["h0", "h0", "h1"], ["h1", "h1", "h1", "h0"]]
    observed = [["o0", "o0", "o0"], ["o1", "o1", "o1", "o1"]]

    sim = learning.convert_to_simulations(hidden_list=hidden, observed_list=observed)

    hmm = learning.supervised_learning(
        simulations=sim,
        hidden_states=hidden_states,
        observable_states=observable_states,
        transition_tolerance=eps,
        emission_tolerance=eps,
        start_tolerance=eps,
    )

    start_probs = hmm.start_probs
    emission_probs = hmm.emission_probs
    transition_probs = hmm.transition_probs

    assert math.isclose(start_probs["h0"], 0.5)
    assert math.isclose(start_probs["h1"], 0.5)
    assert math.isclose(transition_probs[("h0", "h0")], 0.5)
    assert math.isclose(transition_probs[("h0", "h1")], 0.5)
    assert math.isclose(transition_probs[("h1", "h0")], 1 / 3)
    assert math.isclose(transition_probs[("h1", "h1")], 2 / 3)
    assert math.isclose(emission_probs[("h0", "o0")], 2 / 3)
    assert math.isclose(emission_probs[("h0", "o1")], 1 / 3)
    assert math.isclose(emission_probs[("h1", "o0")], 1 / 4)
    assert math.isclose(emission_probs[("h1", "o1")], 3 / 4)


def test_supervised_learning_non_zero_tolerance():
    eps = 1e-4
    hidden_states = ["h0", "h1"]
    observable_states = ["o0", "o1"]

    hidden = [["h0", "h0", "h1"], ["h1", "h1", "h1", "h0"]]
    observed = [["o0", "o0", "o0"], ["o1", "o1", "o1", "o1"]]

    sim = learning.convert_to_simulations(hidden_list=hidden, observed_list=observed)

    hmm = learning.supervised_learning(
        simulations=sim,
        hidden_states=hidden_states,
        observable_states=observable_states,
        transition_tolerance=eps,
        emission_tolerance=eps,
        start_tolerance=eps,
    )

    start_probs = hmm.start_probs
    emission_probs = hmm.emission_probs
    transition_probs = hmm.transition_probs

    assert math.isclose(start_probs["h0"], 0.5)
    assert math.isclose(start_probs["h1"], 0.5)
    assert math.isclose(transition_probs[("h0", "h0")], 0.5)
    assert math.isclose(transition_probs[("h0", "h1")], 0.5)
    assert math.isclose(transition_probs[("h1", "h0")], (1 + eps) / (3 + 2 * eps))
    assert math.isclose(transition_probs[("h1", "h1")], (2 + eps) / (3 + 2 * eps))
    assert math.isclose(emission_probs[("h0", "o0")], (2 + eps) / (3 + 2 * eps))
    assert math.isclose(emission_probs[("h0", "o1")], (1 + eps) / (3 + 2 * eps))
    assert math.isclose(emission_probs[("h1", "o0")], (1 + eps) / (4 + 2 * eps))
    assert math.isclose(emission_probs[("h1", "o1")], (3 + eps) / (4 + 2 * eps))


def test_supervised_learning_extra_hidden_observed():
    eps = 0
    hidden_states = ["h0", "h1", "h2"]
    observable_states = ["o0", "o1", "o2"]

    hidden = [["h0", "h0", "h1"], ["h1", "h1", "h1", "h0"]]
    observed = [["o0", "o0", "o0"], ["o1", "o1", "o1", "o1"]]

    sim = learning.convert_to_simulations(hidden_list=hidden, observed_list=observed)

    hmm = learning.supervised_learning(
        simulations=sim,
        hidden_states=hidden_states,
        observable_states=observable_states,
        transition_tolerance=eps,
        emission_tolerance=eps,
        start_tolerance=eps,
    )

    start_probs = hmm.start_probs
    emission_probs = hmm.emission_probs
    transition_probs = hmm.transition_probs

    assert math.isclose(start_probs["h0"], 0.5)
    assert math.isclose(start_probs["h1"], 0.5)
    assert math.isclose(start_probs["h2"], 0)
    assert math.isclose(transition_probs[("h0", "h0")], 0.5)
    assert math.isclose(transition_probs[("h0", "h1")], 0.5)
    assert math.isclose(transition_probs[("h0", "h2")], 0)
    assert math.isclose(transition_probs[("h1", "h0")], 1 / 3)
    assert math.isclose(transition_probs[("h1", "h1")], 2 / 3)
    assert math.isclose(transition_probs[("h1", "h2")], 0)
    assert math.isclose(transition_probs[("h2", "h0")], 1 / 3)
    assert math.isclose(transition_probs[("h2", "h1")], 1 / 3)
    assert math.isclose(transition_probs[("h2", "h2")], 1 / 3)
    assert math.isclose(emission_probs[("h0", "o0")], 2 / 3)
    assert math.isclose(emission_probs[("h0", "o1")], 1 / 3)
    assert math.isclose(emission_probs[("h0", "o2")], 0)
    assert math.isclose(emission_probs[("h1", "o0")], 1 / 4)
    assert math.isclose(emission_probs[("h1", "o1")], 3 / 4)
    assert math.isclose(emission_probs[("h1", "o2")], 0)
    assert math.isclose(emission_probs[("h2", "o0")], 1 / 3)
    assert math.isclose(emission_probs[("h2", "o1")], 1 / 3)
    assert math.isclose(emission_probs[("h2", "o2")], 1 / 3)


def test_supervised_learning_priors():
    eps = 0
    hidden_states = ["h0", "h1", "h2"]
    observable_states = ["o0", "o1", "o2"]

    hidden = [["h0", "h0", "h1"], ["h1", "h1", "h1", "h0"]]
    observed = [["o0", "o0", "o0"], ["o1", "o1", "o1", "o1"]]

    sim = learning.convert_to_simulations(hidden_list=hidden, observed_list=observed)

    transition_prior = {("h2", "h2"): 1}
    emission_prior = {("h2", "o2"): 1 / 2, ("h2", "o0"): 1 / 2}

    hmm = learning.supervised_learning(
        simulations=sim,
        hidden_states=hidden_states,
        observable_states=observable_states,
        transition_tolerance=eps,
        emission_tolerance=eps,
        start_tolerance=eps,
        transition_prior=transition_prior,
        emission_prior=emission_prior,
    )

    start_probs = hmm.start_probs
    emission_probs = hmm.emission_probs
    transition_probs = hmm.transition_probs

    assert math.isclose(start_probs["h0"], 0.5)
    assert math.isclose(start_probs["h1"], 0.5)
    assert math.isclose(start_probs["h2"], 0)
    assert math.isclose(transition_probs[("h0", "h0")], 0.5)
    assert math.isclose(transition_probs[("h0", "h1")], 0.5)
    assert math.isclose(transition_probs[("h0", "h2")], 0)
    assert math.isclose(transition_probs[("h1", "h0")], 1 / 3)
    assert math.isclose(transition_probs[("h1", "h1")], 2 / 3)
    assert math.isclose(transition_probs[("h1", "h2")], 0)
    assert math.isclose(transition_probs[("h2", "h0")], 0)
    assert math.isclose(transition_probs[("h2", "h1")], 0)
    assert math.isclose(transition_probs[("h2", "h2")], 1)
    assert math.isclose(emission_probs[("h0", "o0")], 2 / 3)
    assert math.isclose(emission_probs[("h0", "o1")], 1 / 3)
    assert math.isclose(emission_probs[("h0", "o2")], 0)
    assert math.isclose(emission_probs[("h1", "o0")], 1 / 4)
    assert math.isclose(emission_probs[("h1", "o1")], 3 / 4)
    assert math.isclose(emission_probs[("h1", "o2")], 0)
    assert math.isclose(emission_probs[("h2", "o0")], 1 / 2)
    assert math.isclose(emission_probs[("h2", "o1")], 0)
    assert math.isclose(emission_probs[("h2", "o2")], 1 / 2)


def test_supervised_learning_no_hidden_states():
    sim = learning.convert_to_simulations(hidden_list=[["h0"]], observed_list=[["o0"]])
    with pytest.raises(InvalidInputError, match="No hidden states"):
        learning.supervised_learning(
            simulations=sim,
            hidden_states=[],
            observable_states=["o0"],
        )


def test_supervised_learning_no_observable_states():
    sim = learning.convert_to_simulations(hidden_list=[["h0"]], observed_list=[["o0"]])
    with pytest.raises(InvalidInputError, match="No observable states"):
        learning.supervised_learning(
            simulations=sim,
            hidden_states=["h0"],
            observable_states=[],
        )


def test_supervised_learning_default_tolerances():
    # Calling without explicit tolerances should use default 1e-4 and
    # produce a valid HMM (probabilities sum to 1).
    hidden = [["h0", "h0", "h1"]]
    observed = [["o0", "o0", "o1"]]
    sim = learning.convert_to_simulations(hidden_list=hidden, observed_list=observed)

    hmm = learning.supervised_learning(
        simulations=sim,
        hidden_states=["h0", "h1"],
        observable_states=["o0", "o1"],
    )

    start_probs = hmm.start_probs
    transition_probs = hmm.transition_probs
    emission_probs = hmm.emission_probs

    # Start probs must sum to 1.
    assert math.isclose(sum(start_probs.values()), 1.0)
    # Transition rows from each hidden state must sum to 1.
    for h in ["h0", "h1"]:
        row_sum = sum(transition_probs[(h, h2)] for h2 in ["h0", "h1"])
        assert math.isclose(row_sum, 1.0), f"Transition row for {h} does not sum to 1"
    # Emission rows from each hidden state must sum to 1.
    for h in ["h0", "h1"]:
        row_sum = sum(emission_probs[(h, o)] for o in ["o0", "o1"])
        assert math.isclose(row_sum, 1.0), f"Emission row for {h} does not sum to 1"


@pytest.mark.parametrize("constrained", [True, False])
def test_mcem_runs_and_returns_log_prob(constrained):
    # Regression test for three bugs that were fixed in mcem.py:
    #   1. generate_hidden(observed) -> generate_hidden(len(observed))
    #   2. prev_log_prob != nan  -> not math.isnan(prev_log_prob)  (NaN != NaN is always True)
    #   3. math.abs(...)         -> abs(...)  (math.abs does not exist)
    #   4. app.hmm               -> app.hidden_markov_model  (the numeric HMM lacked log_probability)
    # mcem takes a ConstrainedGraphicalModel or a bare HMM as app.
    from conin.algorithms import learning
    import conin.examples.hidden_markov_model as tc

    chmm = in_family(tc.sticky_h0_count_hmm(), "oracle")
    rng = np.random.default_rng(0)
    observed = generate_observed_from_hidden(
        chmm.model, rejection_sample_hidden(chmm, 11, rng=rng), rng=rng
    )

    def run(seed):
        return learning.learn(
            chmm if constrained else chmm.model,
            [observed],
            method="mcem",
            max_iterations=3,
            samples_per_iteration=2,
            rng=seed,
        )

    results = run(1)
    assert isinstance(results, LearningResults)
    # The learned HMM keeps the constraints of the model it started from.
    if constrained:
        assert results.model.constraints == chmm.constraints
        assert isinstance(results.model.model, HiddenMarkovModel)
    else:
        assert isinstance(results.model, HiddenMarkovModel)
    log_prob = results.history[-1]
    assert math.isfinite(log_prob) and log_prob < 0
    # The rng is the only source of randomness.
    assert run(1).history == results.history


def _mcem_spy(monkeypatch):
    """Record what mcem samples, scores and trains on (and from which HMM)."""
    import importlib

    mcem_module = importlib.import_module("conin.algorithms.learning.oracle.mcem_hmm")

    record = munch.Munch(sampled_from=[], sampled=[], scored=[], trained=[])
    orig_sample = mcem_module._rejection_sample_posterior

    def sample_posterior(cmodel, observed, *, rng):
        hidden = orig_sample(cmodel, observed, rng=rng)
        record.sampled_from.append(cmodel.model)
        record.sampled.append(hidden)
        return hidden

    monkeypatch.setattr(mcem_module, "_rejection_sample_posterior", sample_posterior)

    orig_supervised = mcem_module.supervised_learning

    def supervised_learning(*, simulations, **kwargs):
        record.trained.append([sim.hidden for sim in simulations])
        hmm = orig_supervised(simulations=simulations, **kwargs)
        record.fitted = getattr(record, "fitted", []) + [hmm]
        return hmm

    monkeypatch.setattr(mcem_module, "supervised_learning", supervised_learning)
    return record


def test_mcem_samples_from_the_reestimated_hmm(monkeypatch):
    # Regression: mcem re-estimated the HMM but
    # kept sampling from the original one (the constrained model it was given).
    import conin.examples.hidden_markov_model as tc

    record = _mcem_spy(monkeypatch)
    chmm = in_family(tc.sticky_h0_count_hmm(), "oracle")
    observed = ["o0"] * 11
    learning.learn(
        chmm,
        [observed],
        method="mcem",
        max_iterations=3,
        samples_per_iteration=2,
        tolerance=-1,  # run every iteration
        rng=0,
    )
    # 2 samples per iteration; iteration k > 0 samples from the HMM fitted in
    # iteration k - 1, not from the original one.
    assert record.sampled_from[0] is chmm.model and record.sampled_from[1] is chmm.model
    n_iter = len(record.trained)
    assert n_iter >= 2
    for k in range(1, n_iter):
        assert record.sampled_from[2 * k] is record.fitted[k - 1]
        assert record.sampled_from[2 * k + 1] is record.fitted[k - 1]
    # The user's model is not changed.
    assert chmm.model is not record.fitted[-1]


def test_mcem_trains_on_the_samples_it_scores(monkeypatch):
    # Regression: mcem sampled
    # twice per sample, scoring one sequence and training on another.
    import conin.examples.hidden_markov_model as tc

    record = _mcem_spy(monkeypatch)
    chmm = in_family(tc.sticky_h0_count_hmm(), "oracle")
    observed = ["o0", "o1"] * 6
    results = learning.learn(
        chmm,
        [observed],
        method="mcem",
        max_iterations=1,
        samples_per_iteration=3,
        rng=1,
    )
    # One draw per sample, and those are the training sequences.
    assert len(record.sampled) == 3
    assert record.trained == [record.sampled]
    expected = (
        sum(log_probability(chmm.model, h, observed=observed) for h in record.sampled)
        / 3
    )
    assert results.history == pytest.approx([expected])
    assert results.iterations == 1
    # One iteration was asked for and none had a previous value to converge from.
    assert results.termination_condition == "max_iterations"
    assert results.model.model is record.fitted[-1]


# ---------------------------------------------------------------------
# mcem: convergence, max_iterations and the input checks
# ---------------------------------------------------------------------


def _mcem_args(**kwargs):
    import conin.examples.hidden_markov_model as tc

    args = dict(
        model=tc.sticky_hmm(),
        observations=[["o0", "o1", "o1", "o0", "o1", "o0"]],
        method="mcem",
        samples_per_iteration=2,
        rng=0,
    )
    args.update(kwargs)
    return args


def test_mcem_stops_when_the_log_probability_converges(monkeypatch):
    # It never updated the previous log-probability, so the convergence test
    # never ran and every call did max_iterations iterations.
    record = _mcem_spy(monkeypatch)
    results = learning.learn(**_mcem_args(max_iterations=50, tolerance=1e-6))
    assert 2 <= len(record.trained) < 50
    assert results.termination_condition == "converged" and results.status == "ok"
    assert results.iterations == len(record.trained) == len(results.history)


def test_mcem_runs_max_iterations_without_convergence(monkeypatch):
    record = _mcem_spy(monkeypatch)
    results = learning.learn(**_mcem_args(max_iterations=4, tolerance=-1))
    assert len(record.trained) == 4
    # A negative tolerance asks for every iteration.
    assert results.termination_condition == "fixed_iterations"
    assert results.status == "ok" and results.iterations == 4


def test_mcem_default_options(monkeypatch):
    record = _mcem_spy(monkeypatch)
    args = _mcem_args()
    del args["samples_per_iteration"]
    results = learning.learn(**args)
    assert len(record.sampled) == 10 * len(record.trained)
    assert 1 <= len(record.trained) <= 100
    assert results.history[-1] < 0


def test_mcem_a_larger_log_probability_does_not_raise(monkeypatch):
    # The average log-probability is a Monte Carlo estimate; mcem asserted that
    # it never increased.  Make it increase on purpose.
    from conin.algorithms.learning.oracle import mcem_hmm

    scores = iter([-10.0, -5.0, -5.0, -5.0])
    monkeypatch.setattr(
        mcem_hmm, "log_probability", lambda model, hidden, observed: next(scores)
    )
    results = learning.learn(**_mcem_args(samples_per_iteration=1, max_iterations=10))
    # -10, then -5 (larger), then -5 again: converged.
    assert results.history == (-10.0, -5.0, -5.0)
    assert results.termination_condition == "converged"


@pytest.mark.parametrize(
    "kwargs,match",
    [
        (dict(observations=[[]]), "No observed states"),
        (dict(observations=[]), "at least one observed sequence"),
        (dict(observations=[["o0"], ["o1"]]), "exactly one observed sequence"),
        (dict(samples_per_iteration=0), "greater than or equal to 1"),
        (dict(tolerance=float("nan")), "finite number"),
        (dict(method="bogus"), "Unsupported learning method"),
    ],
)
def test_mcem_input_checks(kwargs, match):
    with pytest.raises(InvalidInputError, match=match):
        learning.learn(**_mcem_args(**kwargs))


@pytest.mark.parametrize(
    "old", ["convergence_tolerance", "hidden_states", "observable_states", "app"]
)
def test_mcem_old_arguments_raise(old):
    with pytest.raises(TypeError, match=f"Unexpected options .*{old}"):
        learning.learn(**_mcem_args(**{old: None}))


def _two_state_hmm(stay, emit):
    """States x, y: each stays with ``stay``, x emits a and y emits b with ``emit``."""
    return HiddenMarkovModel(
        start_probs={"x": 0.5, "y": 0.5},
        transition_probs={
            ("x", "x"): stay,
            ("x", "y"): 1 - stay,
            ("y", "x"): 1 - stay,
            ("y", "y"): stay,
        },
        emission_probs={
            ("x", "a"): emit,
            ("x", "b"): 1 - emit,
            ("y", "a"): 1 - emit,
            ("y", "b"): emit,
        },
    )


def test_mcem_recovers_the_hmm_that_generated_the_data(monkeypatch):
    # mcem sampled the hidden sequences from the HMM without the observations
    # (P(hidden), not P(hidden | observed)): every emission row became the
    # frequency of the observed symbols and the likelihood never improved.
    from conin.algorithms.sampling.unconstrained import generate_observed
    from conin.algorithms.scoring import log_probability_query

    true = _two_state_hmm(stay=0.9, emit=0.9)
    start = _two_state_hmm(stay=0.6, emit=0.6)
    observed = generate_observed(true, 200, rng=np.random.default_rng(0))

    def log_likelihood(hmm):
        evidence = {("E", t): o for t, o in enumerate(observed)}
        return log_probability_query(hmm, evidence, stop=len(observed) - 1)

    record = _mcem_spy(monkeypatch)
    learning.learn(
        start,
        [observed],
        method="mcem",
        samples_per_iteration=20,
        max_iterations=20,
        tolerance=-1,
        rng=1,
    )
    fitted = record.fitted[-1]
    # Close to the maximum likelihood, which is at least the true model's.
    assert log_likelihood(fitted) > log_likelihood(start) + 25
    assert log_likelihood(fitted) > log_likelihood(true) - 3
    for key, p in true.emission_probs.items():
        assert fitted.emission_probs[key] == pytest.approx(p, abs=0.15), key
    for key, p in true.transition_probs.items():
        assert fitted.transition_probs[key] == pytest.approx(p, abs=0.15), key


def test_mcem_without_iterations_returns_the_starting_model():
    import conin.examples.hidden_markov_model as tc

    hmm = tc.sticky_hmm()
    results = learning.learn(**_mcem_args(model=hmm, max_iterations=0))
    assert results.model is hmm
    assert results.history == () and results.iterations == 0
    assert results.termination_condition == "fixed_iterations"


def test_learning_results_reject_a_map_condition():
    with pytest.raises(ValueError, match="cannot have termination condition"):
        LearningResults(model=None, termination_condition="optimal")
    with pytest.raises(ValueError, match="iterations must be"):
        LearningResults(model=None, termination_condition="converged", iterations=-1)


def test_supervised_learning_takes_hidden_and_observed():
    hidden = [["h0", "h0", "h1"], ["h1", "h1", "h1", "h0"]]
    observed = [["o0", "o0", "o0"], ["o1", "o1", "o1", "o1"]]
    states = dict(hidden_states=["h0", "h1"], observable_states=["o0", "o1"])
    from_lists = learning.supervised_learning(
        hidden=hidden, observed=observed, **states
    )
    sim = learning.convert_to_simulations(hidden_list=hidden, observed_list=observed)
    from_sims = learning.supervised_learning(simulations=sim, **states)
    assert from_lists.transition_probs == from_sims.transition_probs
    assert from_lists.emission_probs == from_sims.emission_probs
    assert from_lists.start_probs == from_sims.start_probs


@pytest.mark.parametrize(
    "data, match",
    [
        ({}, "not both or neither"),
        (
            dict(hidden=[["h0"]], observed=[["o0"]], simulations=[]),
            "not both or neither",
        ),
        (dict(hidden=[["h0"]]), "needs both hidden= and observed="),
        (
            dict(hidden=[["h0"]], observed=[["o0"], ["o0"]]),
            "1 sequences but observed has 2",
        ),
        (
            dict(hidden=[["h0"]], observed=[["o0"]], start_tolerance=-1.0),
            "start_tolerance=-1.0",
        ),
        (
            dict(hidden=[["h0"]], observed=[["o0"]], emission_tolerance=float("nan")),
            "emission_tolerance=nan",
        ),
    ],
)
def test_supervised_learning_input_checks(data, match):
    with pytest.raises(InvalidInputError, match=match):
        learning.supervised_learning(
            hidden_states=["h0"], observable_states=["o0"], **data
        )


def test_supervised_learning_rejects_unknown_arguments():
    with pytest.raises(
        TypeError, match="Unexpected options for supervised_learning: bogus"
    ):
        learning.supervised_learning(
            hidden=[["h0"]],
            observed=[["o0"]],
            hidden_states=["h0"],
            observable_states=["o0"],
            bogus=1,
        )

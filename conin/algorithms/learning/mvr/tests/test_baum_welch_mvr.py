import dataclasses
import itertools
import math
import warnings

import numpy as np
import pytest

from conin.constraints.mvr.tests.mvr_builders import (
    as_obs_map,
    make_end_state_inhom_mvr,
    make_forbid_mvr,
    make_parity_mvr,
    mvr_accepts,
    score_path,
)
from conin.exceptions import InfeasibleQueryError, InvalidInputError
from conin.constrained_models import ConstrainedGraphicalModel
from conin.graphical_models import HiddenMarkovModel, random_hmm

# importorskip only catches ImportError; a broken torch install raises OSError.
try:
    import torch  # noqa: F401
except (ImportError, OSError) as exc:
    pytest.skip(f"torch not available: {exc}", allow_module_level=True)

from conin.algorithms.learning import learn  # noqa: E402
from conin.algorithms.learning.mvr.baum_welch import (  # noqa: E402
    mvr_forward_backward,
)


def _mvr_baum_welch(model, observations, **options):
    """``learn(method="mvr_baum_welch")``, with the learned HMM as ``model``.

    ``learn`` gives a constrained model the learned HMM with its
    constraints (test_learn.py checks that); these tests check the HMM.
    """
    results = learn(model, observations, method="mvr_baum_welch", **options)
    if isinstance(results.model, ConstrainedGraphicalModel):
        results = dataclasses.replace(results, model=results.model.model)
    return results


# ===========================
# Reference implementation
# ===========================


def brute_force_posteriors(hmm, mvrs, observed, T):
    """Enumerate feasible paths and accumulate exact posterior marginals."""
    obs_map = as_obs_map(observed)
    hidden_states = list(hmm.hidden_states)
    index = {h: i for i, h in enumerate(hidden_states)}
    K = len(hidden_states)

    paths, scores = [], []

    for path in itertools.product(hidden_states, repeat=T):
        if all(mvr_accepts(mvr, path, T) for mvr in mvrs):
            paths.append(path)
            scores.append(score_path(hmm, list(path), obs_map))

    if not paths:
        return None, None, -math.inf

    scores = np.asarray(scores)
    peak = scores.max()
    loglik = float(np.log(np.exp(scores - peak).sum()) + peak)

    weights = np.exp(scores - loglik)

    gamma = np.zeros((T, K))
    xi = np.zeros((max(T - 1, 0), K, K))

    for weight, path in zip(weights, paths):
        for t in range(T):
            gamma[t, index[path[t]]] += weight
        for t in range(T - 1):
            xi[t, index[path[t]], index[path[t + 1]]] += weight

    return gamma, xi, loglik


def brute_force_counts(hmm, mvrs, observations, horizons):
    """Pooled expected sufficient statistics, straight from the enumeration."""
    K = hmm.num_hidden_states
    num_observed = hmm.num_observable_states

    init_counts = np.zeros(K)
    trans_counts = np.zeros((K, K))
    emit_counts = np.zeros((K, num_observed))
    total_loglik = 0.0

    for observed, T in zip(observations, horizons):
        gamma, xi, loglik = brute_force_posteriors(hmm, mvrs, observed, T)

        init_counts += gamma[0]
        trans_counts += xi.sum(axis=0)
        total_loglik += loglik

        for t, o in as_obs_map(observed).items():
            emit_counts[
                :, hmm.representation("matvec").observable_to_internal[o]
            ] += gamma[t]

    return init_counts, trans_counts, emit_counts, total_loglik


def assert_matches_brute_force(hmm, mvrs, observed, T=None):
    if T is None:
        T = len(observed)

    model = ConstrainedGraphicalModel(hmm, mvrs)

    gamma, xi, loglik = mvr_forward_backward(model, observed, time_horizon=T)
    expected_gamma, expected_xi, expected_loglik = brute_force_posteriors(
        hmm, mvrs, observed, T
    )

    assert loglik == pytest.approx(expected_loglik, abs=1e-9)
    assert gamma.numpy() == pytest.approx(expected_gamma, abs=1e-9)
    assert xi.numpy() == pytest.approx(expected_xi, abs=1e-9)

    return gamma, xi, loglik


@pytest.fixture
def hmm():
    return random_hmm(
        hidden_states=["A", "B", "C"],
        observable_states=["o0", "o1"],
        rng=7,
    )


@pytest.fixture
def observed():
    return ["o0", "o1", "o1", "o0", "o1"]


# ===========================
# Posteriors against brute force
# ===========================


def test_forward_backward_single_time_step(hmm):
    mvr = make_forbid_mvr(hidden_states=hmm.hidden_states, forbidden_state="A")
    gamma, xi, _ = assert_matches_brute_force(hmm, [mvr], ["o1"])

    assert gamma.shape == (1, 3)
    assert xi.shape == (0, 3, 3)


@pytest.mark.parametrize("seed", range(12))
def test_forward_backward_random_instances(seed):
    # Covers empty and mixed constraint sets, both MVR types, and varied windows.
    rng = np.random.default_rng(seed)

    hidden_states = ["A", "B", "C"]
    observable_states = ["o0", "o1"]

    model_hmm = random_hmm(
        hidden_states=hidden_states, observable_states=observable_states, rng=seed
    )
    T = int(rng.integers(2, 7))
    observed = [observable_states[i] for i in rng.integers(0, 2, size=T)]

    mvrs = []

    if seed % 3:
        start = int(rng.integers(0, T))
        mvrs.append(
            make_forbid_mvr(
                hidden_states=hidden_states,
                forbidden_state="A",
                time_range=[start, int(rng.integers(start, T))],
            )
        )
    if seed % 2:
        if seed % 4 == 1:
            mvrs.append(make_parity_mvr(hidden_states=hidden_states, target_state="B"))
        else:
            start = int(rng.integers(0, T))
            end = int(rng.integers(start, T))
            mvrs.append(
                make_end_state_inhom_mvr(
                    hidden_states=hidden_states,
                    target_state="C",
                    time_horizon=end - start,
                    time_range=[start, end],
                )
            )

    assert_matches_brute_force(model_hmm, mvrs, observed)


# ===========================
# Internal consistency
# ===========================


def test_augmented_posterior_marginalizes_to_gamma(hmm, observed):
    mvrs = [
        make_forbid_mvr(
            hidden_states=hmm.hidden_states, forbidden_state="A", time_range=[0, 2]
        ),
        make_parity_mvr(hidden_states=hmm.hidden_states, target_state="B"),
    ]
    model = ConstrainedGraphicalModel(hmm, mvrs)

    gamma, _, _, augmented = mvr_forward_backward(
        model, observed, return_augmented=True
    )

    assert len(augmented) == len(observed)

    for t, slice_t in enumerate(augmented):
        # Only the MVRs active at t carry an axis, so the shape is dynamic.
        expected_axes = 1 + len(mvrs) if t <= 2 else 2
        assert slice_t.dim() == expected_axes
        assert slice_t.reshape(3, -1).sum(dim=1).numpy() == pytest.approx(
            gamma[t].numpy(), abs=1e-9
        )


def test_forward_backward_raises_on_infeasible_constraints(hmm, observed):
    mvrs = [
        make_forbid_mvr(hidden_states=hmm.hidden_states, forbidden_state=h)
        for h in hmm.hidden_states
    ]
    model = ConstrainedGraphicalModel(hmm, mvrs)

    with pytest.raises(InfeasibleQueryError, match="No feasible augmented path"):
        mvr_forward_backward(model, observed)


def test_baum_welch_keeps_the_infeasible_error_of_a_sequence(hmm, observed):
    mvrs = [
        make_forbid_mvr(hidden_states=hmm.hidden_states, forbidden_state=h)
        for h in hmm.hidden_states
    ]
    model = ConstrainedGraphicalModel(hmm, mvrs)

    with pytest.raises(InfeasibleQueryError, match="Sequence 0: No feasible"):
        _mvr_baum_welch(model, [observed])


# ===========================
# Baum-Welch
# ===========================


def make_batch(observable_states, *, count, length, seed):
    rng = np.random.default_rng(seed)

    return [
        [
            observable_states[i]
            for i in rng.integers(0, len(observable_states), size=length)
        ]
        for _ in range(count)
    ]


def test_one_em_step_matches_brute_force_counts(hmm):
    # The M step is the normalization of the expected counts, so reproducing the
    # updated parameters from enumerated counts pins the whole iteration.
    mvr = make_forbid_mvr(
        hidden_states=hmm.hidden_states, forbidden_state="A", time_range=[0, 2]
    )
    model = ConstrainedGraphicalModel(hmm, mvr)

    observations = make_batch(["o0", "o1"], count=3, length=5, seed=1)

    # One iteration is one E step followed by one M step.
    results = _mvr_baum_welch(
        model, observations, max_iterations=1, tolerance=0.0, pseudocount=0.0
    )
    fitted = results.model
    history = list(results.history)

    init_counts, trans_counts, emit_counts, loglik = brute_force_counts(
        hmm, [mvr], observations, [5] * len(observations)
    )

    assert history[0] == pytest.approx(loglik, abs=1e-9)
    assert np.asarray(
        fitted.representation("matvec").start_vec.tolist()
    ) == pytest.approx(init_counts / init_counts.sum(), abs=1e-9)
    assert np.asarray(
        fitted.representation("matvec").transition_mat.tolist()
    ) == pytest.approx(trans_counts / trans_counts.sum(axis=1, keepdims=True), abs=1e-9)
    assert np.asarray(
        fitted.representation("matvec").emission_mat.tolist()
    ) == pytest.approx(emit_counts / emit_counts.sum(axis=1, keepdims=True), abs=1e-9)


def test_em_keeps_rows_that_collect_no_mass(hmm, observed):
    # Rows with no expected mass have no maximizer and must remain unchanged.
    mvr = make_forbid_mvr(hidden_states=hmm.hidden_states, forbidden_state="A")
    model = ConstrainedGraphicalModel(hmm, mvr)

    results = _mvr_baum_welch(model, [observed], max_iterations=5, tolerance=0.0)
    fitted = results.model

    a = hmm.representation("matvec").hidden_to_internal["A"]

    assert np.asarray(fitted.representation("matvec").transition_mat.tolist())[
        a
    ] == pytest.approx(
        np.asarray(hmm.representation("matvec").transition_mat.tolist())[a]
    )
    assert np.asarray(fitted.representation("matvec").emission_mat.tolist())[
        a
    ] == pytest.approx(
        np.asarray(hmm.representation("matvec").emission_mat.tolist())[a]
    )
    assert fitted.representation("matvec").start_vec.tolist()[a] == pytest.approx(
        0.0, abs=1e-7
    )


@pytest.mark.parametrize("seed", range(3))
def test_em_log_likelihood_is_monotone(seed):
    hidden_states = ["A", "B", "C"]
    observable_states = ["o0", "o1"]

    start_hmm = random_hmm(
        hidden_states=hidden_states, observable_states=observable_states, rng=seed
    )
    mvrs = [
        make_forbid_mvr(
            hidden_states=hidden_states, forbidden_state="A", time_range=[0, 3]
        ),
        make_parity_mvr(hidden_states=hidden_states, target_state="B"),
    ]
    model = ConstrainedGraphicalModel(start_hmm, mvrs)

    observations = make_batch(observable_states, count=4, length=6, seed=seed)

    results = _mvr_baum_welch(model, observations, max_iterations=25, tolerance=0.0)
    history = list(results.history)

    assert len(history) == 25
    # Exact EM on this objective, so any decrease is a bug rather than noise.
    assert np.diff(history).min() >= -1e-9


def test_em_handles_mixed_lengths_and_observation_forms():
    hidden_states = ["A", "B", "C"]
    observable_states = ["o0", "o1"]

    start_hmm = random_hmm(
        hidden_states=hidden_states, observable_states=observable_states, rng=5
    )
    mvr = make_forbid_mvr(
        hidden_states=hidden_states, forbidden_state="A", time_range=[0, 2]
    )
    model = ConstrainedGraphicalModel(start_hmm, mvr)

    observations = [["o0", "o1", "o0", "o1"], {0: "o1", 3: "o0"}, ["o1"] * 6]

    results = _mvr_baum_welch(
        model,
        observations,
        time_horizons=[None, 5, None],
        max_iterations=12,
        tolerance=0.0,
    )
    history = list(results.history)

    assert np.diff(history).min() >= -1e-9


def test_em_leaves_the_caller_model_untouched(hmm, observed):
    mvr = make_forbid_mvr(hidden_states=hmm.hidden_states, forbidden_state="A")
    model = ConstrainedGraphicalModel(hmm, mvr)

    before = np.asarray(hmm.representation("matvec").transition_mat.tolist()).copy()

    results = _mvr_baum_welch(model, [observed], max_iterations=5, tolerance=0.0)
    fitted = results.model

    assert np.asarray(
        hmm.representation("matvec").transition_mat.tolist()
    ) == pytest.approx(before)
    assert fitted is not hmm
    assert not np.allclose(
        np.asarray(fitted.representation("matvec").transition_mat.tolist()), before
    )


def test_em_write_back_preserves_indexing_and_rebuilds_repn(hmm, observed):
    # A write-back that permuted the internal order would misalign the
    # constraints, which were built against the original indices.
    mvr = make_forbid_mvr(hidden_states=hmm.hidden_states, forbidden_state="A")
    model = ConstrainedGraphicalModel(hmm, mvr)

    results = _mvr_baum_welch(model, [observed], max_iterations=3, tolerance=0.0)
    fitted = results.model

    assert (
        fitted.representation("matvec").hidden_to_internal
        == hmm.representation("matvec").hidden_to_internal
    )
    assert (
        fitted.representation("matvec").observable_to_internal
        == hmm.representation("matvec").observable_to_internal
    )
    assert fitted.hidden_states == hmm.hidden_states
    assert fitted.observable_states == hmm.observable_states

    # Stale arrays would leave inference running on the pre-fit parameters.
    # Row sums are not checked: the HiddenMarkovModel constructor validates them.
    repn = ConstrainedGraphicalModel(fitted).representation("matvec")
    assert (
        repn.transition_mat.tolist()
        == fitted.representation("matvec").transition_mat.tolist()
    )


def test_em_stops_at_the_convergence_tolerance(hmm, observed):
    mvr = make_forbid_mvr(hidden_states=hmm.hidden_states, forbidden_state="A")
    model = ConstrainedGraphicalModel(hmm, mvr)

    results = _mvr_baum_welch(model, [observed], max_iterations=200, tolerance=1e-8)
    fitted = results.model
    history = list(results.history)

    assert len(history) < 200
    assert abs(history[-1] - history[-2]) < 1e-8
    assert results.termination_condition == "converged" and results.status == "ok"
    assert results.iterations == len(history) - 1

    # Converged, so no update followed the last entry: it scores exactly the
    # model that came back.
    fitted_model = ConstrainedGraphicalModel(fitted, mvr)
    assert mvr_forward_backward(fitted_model, observed)[2] == pytest.approx(
        history[-1], abs=1e-9
    )


def test_em_history_starts_at_the_input_model(hmm, observed):
    mvr = make_forbid_mvr(hidden_states=hmm.hidden_states, forbidden_state="A")
    model = ConstrainedGraphicalModel(hmm, mvr)

    # A tolerance this tight cannot be met in three iterations, so the run also
    # exercises the not-converged termination.
    results = _mvr_baum_welch(model, [observed], max_iterations=3, tolerance=1e-14)
    history = list(results.history)
    assert results.termination_condition == "max_iterations"
    assert results.status == "aborted" and results.iterations == 3
    assert "without reaching tolerance=1e-14" in results.termination_message

    assert history[0] == pytest.approx(
        mvr_forward_backward(model, observed)[2], abs=1e-9
    )
    assert len(history) == 3


@pytest.mark.parametrize(
    "block, attribute",
    [
        ("start", "start_vec"),
        ("transition", "transition_mat"),
        ("emission", "emission_mat"),
    ],
)
def test_em_updates_only_the_requested_blocks(hmm, observed, block, attribute):
    mvr = make_forbid_mvr(hidden_states=hmm.hidden_states, forbidden_state="A")
    model = ConstrainedGraphicalModel(hmm, mvr)

    results = _mvr_baum_welch(
        model, [observed], max_iterations=3, tolerance=0.0, update=(block,)
    )
    fitted = results.model

    for name in ("start_vec", "transition_mat", "emission_mat"):
        unchanged = np.allclose(
            getattr(fitted.representation("matvec"), name),
            getattr(hmm.representation("matvec"), name),
        )
        assert bool(unchanged) == (name != attribute)


# ===========================
# Structural zeros
# ===========================


def make_sparse_hmm(hidden_states, observable_states):
    """A model with a forbidden transition and a state that emits one symbol."""
    transition = {
        (h1, h2): (0.0 if (h1, h2) == ("A", "C") else 0.5)
        for h1 in hidden_states
        for h2 in hidden_states
    }
    for h1 in hidden_states:
        total = sum(transition[h1, h2] for h2 in hidden_states)
        for h2 in hidden_states:
            transition[h1, h2] /= total

    emission = {
        (h, o): (1.0 if o == observable_states[0] else 0.0) if h == "C" else 0.5
        for h in hidden_states
        for o in observable_states
    }

    hmm = HiddenMarkovModel(
        start_probs={h: 1.0 / len(hidden_states) for h in hidden_states},
        transition_probs=transition,
        emission_probs=emission,
    )

    return hmm


def test_em_preserves_structural_zeros_and_warns():
    hidden_states = ["A", "B", "C"]
    observable_states = ["o0", "o1"]

    sparse = make_sparse_hmm(hidden_states, observable_states)
    mvr = make_forbid_mvr(hidden_states=hidden_states, forbidden_state="A")
    model = ConstrainedGraphicalModel(sparse, mvr)

    observations = make_batch(observable_states, count=3, length=5, seed=2)

    with pytest.warns(UserWarning, match="zero-probability entries"):
        results = _mvr_baum_welch(model, observations, max_iterations=15, tolerance=0.0)
        fitted = results.model

    assert (
        np.asarray(fitted.representation("matvec").transition_mat.tolist())[0, 2] == 0.0
    )
    assert (
        np.asarray(fitted.representation("matvec").emission_mat.tolist())[2, 1] == 0.0
    )


def test_dense_model_does_not_warn(hmm, observed):
    mvr = make_forbid_mvr(hidden_states=hmm.hidden_states, forbidden_state="A")
    model = ConstrainedGraphicalModel(hmm, mvr)

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        _mvr_baum_welch(model, [observed], max_iterations=2, tolerance=0.0)


# ===========================
# Validation
# ===========================


def test_em_names_the_offending_sequence(hmm):
    mvr = make_forbid_mvr(
        hidden_states=hmm.hidden_states, forbidden_state="A", time_range=[0, 4]
    )
    model = ConstrainedGraphicalModel(hmm, mvr)

    with pytest.raises(InvalidInputError, match="Sequence 1"):
        _mvr_baum_welch(model, [["o0"] * 5, ["o1"] * 3], max_iterations=1)


@pytest.mark.parametrize(
    "kwargs, observations, message",
    [
        ({}, [], "at least one observed sequence"),
        ({"update": ("start", "bogus")}, [["o0"]], "update.1='bogus'"),
        ({"time_horizons": [5, 5]}, [["o0"]], "entries but there are"),
    ],
)
def test_em_rejects_bad_arguments(hmm, kwargs, observations, message):
    model = ConstrainedGraphicalModel(hmm)

    with pytest.raises(InvalidInputError, match=message):
        _mvr_baum_welch(model, observations, max_iterations=1, **kwargs)


def test_em_warns_when_the_log_likelihood_decreases(hmm, observed, monkeypatch):
    # EM is monotone, so a decrease means a numerical problem.  Make the
    # E step report a lower log-likelihood at every iteration.
    import importlib

    module = importlib.import_module("conin.algorithms.learning.mvr.baum_welch")
    original = module._e_step_counts
    calls = []

    def decreasing(ctx):
        counts = original(ctx)
        calls.append(None)
        return (*counts[:3], counts[3] - 10.0 * len(calls), *counts[4:])

    monkeypatch.setattr(module, "_e_step_counts", decreasing)
    mvr = make_forbid_mvr(hidden_states=hmm.hidden_states, forbidden_state="A")
    model = ConstrainedGraphicalModel(hmm, mvr)
    with pytest.warns(UserWarning, match="Log-likelihood decreased at iteration 1"):
        results = _mvr_baum_welch(model, [observed], max_iterations=2, tolerance=0.0)
        history = list(results.history)
    assert history[1] < history[0]

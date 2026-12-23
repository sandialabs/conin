import dataclasses
import copy
import itertools
import math
import warnings

import numpy as np
import pytest

from conin.constraints.mvr.tests.mvr_builders import (
    as_obs_map,
    make_end_state_inhom_mvr,
    make_forbid_mvr,
    mvr_accepts,
    score_path,
)
from conin.graphical_models import random_hmm
from conin.exceptions import InfeasibleQueryError, InvalidInputError
from conin.constrained_models import ConstrainedGraphicalModel
from conin.constraints.mvr import mvr_count, mvr_current_state, mvr_timerange

# importorskip only catches ImportError; a broken torch install raises OSError.
try:
    import torch
except (ImportError, OSError) as exc:
    pytest.skip(f"torch not available: {exc}", allow_module_level=True)

from conin.algorithms.learning.mvr.baum_welch import (  # noqa: E402
    _rebuild_hmm,
)
from conin.algorithms.learning.mvr.generalized_em import (  # noqa: E402
    _chain_gradient,
    _constraint_statistics,
)
from conin.algorithms.learning import learn  # noqa: E402


def _mvr_generalized_em(model, observations, **options):
    """``learn(method="mvr_generalized_em")``, with the learned HMM as ``model``.

    ``learn`` gives a constrained model the learned HMM with its
    constraints (test_learn.py checks that); these tests check the HMM.
    """
    results = learn(model, observations, method="mvr_generalized_em", **options)
    if isinstance(results.model, ConstrainedGraphicalModel):
        results = dataclasses.replace(results, model=results.model.model)
    return results


from conin.algorithms.util.mvr_kernels import (  # noqa: E402
    _build_sumprod_ctx,
    _hmm_to_torch,
)


def enumerate_objectives(hmm, constraints, observations, horizons, posterior=None):
    likelihood, surrogate, weights = 0.0, 0.0, []
    counts = [
        np.zeros_like(p)
        for p in (
            hmm.representation("matvec").start_vec.tolist(),
            hmm.representation("matvec").transition_mat.tolist(),
            hmm.representation("matvec").emission_mat.tolist(),
        )
    ]

    def score(path, observed):
        try:
            return score_path(hmm, path, as_obs_map(observed))
        except ValueError:
            return -np.inf

    for i, (observed, horizon) in enumerate(zip(observations, horizons)):
        paths = [
            list(p)
            for p in itertools.product(hmm.hidden_states, repeat=horizon)
            if all(mvr_accepts(c, p, horizon) for c in constraints)
        ]
        scores = np.array([score(p, observed) for p in paths])
        prior = np.array([score(p, {}) for p in paths])
        joint, normalizer = np.logaddexp.reduce(scores), np.logaddexp.reduce(prior)
        weights.append(np.exp(scores - joint))
        q = weights[-1] if posterior is None else posterior[i]
        positive = q > 0
        surrogate += q[positive] @ scores[positive] - normalizer
        likelihood += joint - normalizer
        for path, weight in zip(paths, weights[-1]):
            states = [hmm.representation("matvec").hidden_to_internal[h] for h in path]
            counts[0][states[0]] += weight
            for left, right in zip(states, states[1:]):
                counts[1][left, right] += weight
            for t, label in as_obs_map(observed).items():
                counts[2][
                    states[t],
                    hmm.representation("matvec").observable_to_internal[label],
                ] += weight
    return likelihood, surrogate, weights, counts


def make_case(seed):
    hmm = random_hmm(
        hidden_states=["C", "A", "B"], observable_states=["y", "x"], rng=seed
    )
    if seed == 4:
        start = np.asarray(hmm.representation("matvec").start_vec.tolist())
        start[1] = 0.0
        transition = np.asarray(hmm.representation("matvec").transition_mat.tolist())
        transition[0, 1] = 0.0
        hmm = _rebuild_hmm(
            hmm,
            start / start.sum(),
            transition / transition.sum(axis=1, keepdims=True),
            hmm.representation("matvec").emission_mat.tolist(),
        )
    constraints = []
    if seed % 3:
        constraints.append(
            mvr_timerange(mvr_count(mvr_current_state(hmm, {"B"}), ">=1"), [1, 2])
        )
    if seed % 3 == 2:
        constraints.append(
            make_end_state_inhom_mvr(
                hidden_states=hmm.hidden_states,
                target_state="C",
                time_horizon=1,
                time_range=[2, 3],
            )
        )
    observations = [["x", "y", "x", "y"], {0: "y", 2: "x"}, {}]
    horizons = [4, 5, 4]
    if seed == 0:
        observations, horizons = [["x"], {0: "y"}, {}], [1, 2, 1]
    update = ("start", "transition", "emission") if seed % 2 == 0 else ("transition",)
    model = ConstrainedGraphicalModel(hmm, constraints)
    return hmm, model, observations, horizons, update


@pytest.mark.parametrize("seed", range(6))
def test_gem_matches_enumeration(seed):
    hmm, model, observations, horizons, update = make_case(seed)
    constraints = model.representation("mvr").mvrs
    caller, original = hmm, copy.deepcopy(hmm)
    previous = enumerate_objectives(hmm, constraints, observations, horizons)[0]
    initial = previous
    for _ in range(3):
        _, old_q, posterior, counts = enumerate_objectives(
            hmm, constraints, observations, horizons
        )
        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore", message="Initial model has zero-probability"
            )
            results = _mvr_generalized_em(
                ConstrainedGraphicalModel(hmm, constraints),
                observations,
                time_horizons=horizons,
                max_iterations=1,
                tolerance=0,
                pseudocount=0,
                update=update,
                inner_max_iterations=3,
            )
            fitted = results.model
            history = list(results.history)
        score, new_q, _, _ = enumerate_objectives(
            fitted, constraints, observations, horizons, posterior
        )
        assert history == pytest.approx([previous], abs=1e-9)
        assert score >= previous - 1e-9
        assert new_q >= old_q - 1e-9
        if "emission" in update:
            expected = np.asarray(
                hmm.representation("matvec").emission_mat.tolist()
            ).copy()
            totals = counts[2].sum(axis=1, keepdims=True)
            occupied = totals[:, 0] > 0
            expected[occupied] = counts[2][occupied] / totals[occupied]
            assert np.asarray(
                fitted.representation("matvec").emission_mat.tolist()
            ) == pytest.approx(expected, abs=1e-9)
        for name, attr in zip(
            ("start", "transition", "emission"),
            ("start_vec", "transition_mat", "emission_mat"),
        ):
            before = np.asarray(getattr(hmm.representation("matvec"), attr))
            after = np.asarray(getattr(fitted.representation("matvec"), attr))
            assert after[before == 0] == pytest.approx(0)
            if name not in update:
                assert np.array_equal(before, after)
        hmm, previous = fitted, score
    assert previous > initial + 1e-6
    assert caller == original


@pytest.mark.parametrize("seed", range(6))
def test_chain_gradient_matches_finite_differences(seed):
    # The ascent checks above would also pass for Baum-Welch; this pins the Z term.
    hmm, model, observations, horizons, update = make_case(seed)
    constraints = model.representation("mvr").mvrs
    _, _, posterior, counts = enumerate_objectives(
        hmm, constraints, observations, horizons
    )
    logs = list(_hmm_to_torch(hmm, log=True, dtype=torch.float64))
    contexts = {
        t: _build_sumprod_ctx(hmm, constraints, {}, time_horizon=t, dtype=torch.float64)
        for t in set(horizons)
    }
    multiplicities = {t: horizons.count(t) for t in set(horizons)}
    prior, _ = _constraint_statistics(logs, contexts, multiplicities, counts=True)
    gradients = _chain_gradient(
        logs, [torch.tensor(c) / 3 for c in counts], [c / 3 for c in prior], update
    )
    for block, name in enumerate(("start", "transition")):
        if name not in update:
            continue
        for index in np.ndindex(logs[block].shape):
            if not torch.isfinite(logs[block][index]):
                continue
            values = []
            for delta in (-1e-5, 1e-5):
                logits = logs[block].clone()
                logits[index] += delta
                params = [
                    hmm.representation("matvec").start_vec.tolist(),
                    hmm.representation("matvec").transition_mat.tolist(),
                    hmm.representation("matvec").emission_mat.tolist(),
                ]
                params[block] = logits.softmax(-1).tolist()
                perturbed = _rebuild_hmm(hmm, *params)
                values.append(
                    enumerate_objectives(
                        perturbed, constraints, observations, horizons, posterior
                    )[1]
                    / 3
                )
            assert float(gradients[block][index]) == pytest.approx(
                (values[1] - values[0]) / 2e-5, abs=1e-8
            )


def test_pseudocount_keeps_unobserved_emissions_positive():
    hmm = random_hmm(hidden_states=["A", "B"], observable_states=["x", "y", "z"], rng=3)
    emission = hmm.representation("matvec").emission_mat.tolist()
    emission[0] = [0.5, 0.5, 0.0]
    hmm = _rebuild_hmm(
        hmm,
        hmm.representation("matvec").start_vec.tolist(),
        hmm.representation("matvec").transition_mat.tolist(),
        emission,
    )
    model = ConstrainedGraphicalModel(hmm)
    with pytest.warns(UserWarning, match="emission"):
        results = _mvr_generalized_em(
            model, [["x", "y", "x"]], max_iterations=1, tolerance=0
        )
        fitted = results.model
    unobserved = np.asarray(fitted.representation("matvec").emission_mat.tolist())[
        :, hmm.representation("matvec").observable_to_internal["z"]
    ]
    assert unobserved[0] == 0 and unobserved[1] > 0


def test_gem_history():
    # Deliberate executable spec: history follows Baum–Welch.
    hmm = random_hmm(hidden_states=["A", "B"], observable_states=["x", "y"], rng=8)
    model = ConstrainedGraphicalModel(hmm)
    observations = [["x", "x", "y"]]
    results = _mvr_generalized_em(model, observations, max_iterations=2, tolerance=0)
    fitted = results.model
    history = list(results.history)
    assert len(history) == 2
    assert enumerate_objectives(fitted, [], observations, [3])[0] >= history[-1]
    results = _mvr_generalized_em(model, [{}], time_horizons=3)
    fitted = results.model
    history = list(results.history)
    assert history == pytest.approx([0, 0], abs=1e-12)
    assert results.termination_condition == "converged"
    results = _mvr_generalized_em(model, observations, max_iterations=0)
    fitted = results.model
    history = list(results.history)
    assert history == []
    assert results.termination_condition == "fixed_iterations"
    assert results.iterations == 0
    assert (
        fitted.representation("matvec").emission_mat.tolist()
        == hmm.representation("matvec").emission_mat.tolist()
    )


def test_gem_backtracking_failure_retains_parameters():
    hmm = random_hmm(hidden_states=["A", "B"], observable_states=["x", "y"], rng=8)
    model = ConstrainedGraphicalModel(hmm)
    results = _mvr_generalized_em(
        model,
        [["x", "x", "y"]],
        max_iterations=1,
        update=("start", "transition"),
        step_size=1e10,
        max_backtracks=1,
    )
    fitted = results.model
    history = list(results.history)
    assert results.termination_condition == "stalled"
    assert results.status == "warning"
    assert "line search" in results.termination_message
    assert history == pytest.approx([history[0], history[0]])
    assert fitted.representation("matvec").start_vec.tolist() == pytest.approx(
        hmm.representation("matvec").start_vec.tolist()
    )
    assert np.asarray(
        fitted.representation("matvec").transition_mat.tolist()
    ) == pytest.approx(np.asarray(hmm.representation("matvec").transition_mat.tolist()))


@pytest.mark.parametrize(
    "observations, kwargs",
    [
        ([["x"]], {"update": ("start", "bogus")}),
        ([["x"]], {"pseudocount": -1.0}),
        ([["x"]], {"pseudocount": math.nan}),
        ([["x"]], {"max_iterations": -1}),
        ([["x"]], {"max_iterations": 2.0}),
        ([["x"]], {"inner_max_iterations": 0}),
        ([["x"]], {"max_backtracks": 0}),
        ([["x"]], {"step_size": 0.0}),
        ([["x"]], {"step_size": math.inf}),
        ([["x"]], {"inner_tolerance": -1e-3}),
        ([["x"]], {"inner_tolerance": math.nan}),
        ([["x"]], {"tolerance": math.inf}),
        ([], {}),
    ],
    ids=[
        "update",
        "pseudocount",
        "pseudocount-nan",
        "max_iter",
        "max_iter-float",
        "inner_max_iter",
        "max_backtracks",
        "step_size",
        "step_size-inf",
        "inner_tol",
        "inner_tol-nan",
        "tol",
        "empty",
    ],
)
def test_gem_rejects_invalid_arguments(observations, kwargs):
    hmm = random_hmm(hidden_states=["A", "B"], observable_states=["x", "y"], rng=8)
    model = ConstrainedGraphicalModel(hmm)
    if not observations:
        match = "at least one observed sequence"
    else:
        (name,) = kwargs
        match = f"Invalid options for learn.*: {name}"
    with pytest.raises(InvalidInputError, match=match):
        _mvr_generalized_em(model, observations, **kwargs)


def test_generalized_em_keeps_the_infeasible_error_of_a_sequence():
    hmm = random_hmm(hidden_states=["A", "B"], observable_states=["x", "y"], rng=3)
    mvrs = [
        make_forbid_mvr(hidden_states=hmm.hidden_states, forbidden_state=h)
        for h in hmm.hidden_states
    ]
    model = ConstrainedGraphicalModel(hmm, mvrs)

    with pytest.raises(InfeasibleQueryError, match="Sequence 0: No feasible"):
        _mvr_generalized_em(model, [["x", "y"], ["y", "x"]], max_iterations=1)

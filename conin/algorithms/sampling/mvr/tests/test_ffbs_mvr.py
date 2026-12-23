import collections
import itertools
import math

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
from conin.graphical_models import random_hmm
from conin.exceptions import InvalidInputError
from conin.constrained_models import ConstrainedGraphicalModel

from conin.algorithms.sampling import sample
from conin.tests.optional import needs_torch

pytestmark = needs_torch

# Draws per sweep case.
NUM_SAMPLES = 20000

# ===========================
# Helpers
# ===========================


def brute_force_path_posterior(hmm, mvrs, observed, T):
    """Exact posterior over feasible hidden paths, by enumeration."""
    obs_map = as_obs_map(observed)

    weights = {
        path: math.exp(score_path(hmm, list(path), obs_map))
        for path in itertools.product(hmm.hidden_states, repeat=T)
        if all(mvr_accepts(mvr, path, T) for mvr in mvrs)
    }

    total = sum(weights.values())

    return {path: w / total for path, w in weights.items()}


def null_tv_mean(probs):
    """Mean total variation between a correct sample and its own distribution."""
    return 0.5 * sum(
        math.sqrt(2 * p * (1 - p) / (math.pi * NUM_SAMPLES)) for p in probs
    )


def assert_matches_brute_force(hmm, mvrs, observed, T=None, seed=0):
    """Check drawn paths against enumeration: feasibility exactly, shape by TV."""
    if T is None:
        T = len(observed)

    model = ConstrainedGraphicalModel(hmm, mvrs)
    expected = brute_force_path_posterior(hmm, mvrs, observed, T)

    if not expected:
        results = sample(model, method="mvr_ffbs", evidence=observed, stop=T - 1)
        assert results.termination_condition == "infeasible"
        assert results.samples == ()
        return None

    results = sample(
        model,
        method="mvr_ffbs",
        evidence=observed,
        num_samples=NUM_SAMPLES,
        stop=T - 1,
        rng=seed,
    )
    assert results.termination_condition == "completed"
    paths = [list(s.values()) if isinstance(s, dict) else s for s in results.states]

    assert all(len(path) == T for path in paths)

    counts = collections.Counter(tuple(path) for path in paths)

    # An infeasible draw is a bug however the distribution looks.
    assert set(counts) <= set(expected)

    total_variation = 0.5 * sum(
        abs(counts.get(path, 0) / NUM_SAMPLES - p) for path, p in expected.items()
    )

    assert total_variation <= 5 * null_tv_mean(expected.values())

    return paths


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
# Correctness against brute force
# ===========================


@pytest.mark.parametrize("seed", range(25))
def test_ffbs_random_instances_match_brute_force(seed):
    rng = np.random.default_rng(seed)

    hidden_states = [f"h{i}" for i in range(int(rng.integers(2, 4)))]
    observable_states = ["o0", "o1"]

    hmm = random_hmm(
        hidden_states=hidden_states,
        observable_states=observable_states,
        rng=seed,
    )

    T = int(rng.integers(1, 6))
    observed = [observable_states[rng.integers(2)] for _ in range(T)]

    mvrs = []

    # At least one: the constraint machinery is what this is testing.
    for _ in range(int(rng.integers(1, 4))):
        time_range = None
        if rng.random() < 0.6:
            a = int(rng.integers(0, T))
            time_range = [a, int(rng.integers(a, T))]

        shape = rng.integers(3)
        state = hidden_states[rng.integers(len(hidden_states))]

        if shape == 0:
            mvrs.append(
                make_forbid_mvr(
                    hidden_states=hidden_states,
                    forbidden_state=state,
                    time_range=time_range,
                )
            )
        elif shape == 1:
            mvrs.append(
                make_parity_mvr(
                    hidden_states=hidden_states,
                    target_state=state,
                    time_range=time_range,
                )
            )
        else:
            span = (T - 1) if time_range is None else (time_range[1] - time_range[0])
            mvrs.append(
                make_end_state_inhom_mvr(
                    hidden_states=hidden_states,
                    target_state=state,
                    time_horizon=span + int(rng.integers(0, 2)),
                    time_range=time_range,
                )
            )

    # Half the cases drop to a sparse map, leaving some times unobserved.
    if rng.random() < 0.5:
        observed = {t: o for t, o in enumerate(observed) if rng.random() < 0.7}

    assert_matches_brute_force(hmm, mvrs, observed, T=T, seed=seed)


# ===========================
# Options and error handling
# ===========================


def test_ffbs_is_reproducible_under_a_seed(hmm, observed):
    mvr = make_forbid_mvr(hidden_states=hmm.hidden_states, forbidden_state="B")
    model = ConstrainedGraphicalModel(hmm, mvr)

    def draw(seed):
        return sample(
            model, method="mvr_ffbs", evidence=observed, num_samples=32, rng=seed
        ).states

    assert draw(4) == draw(4)
    assert draw(4) != draw(5)


def test_ffbs_return_shapes(hmm, observed):
    mvr = make_forbid_mvr(
        hidden_states=hmm.hidden_states, forbidden_state="B", time_range=[1, 3]
    )
    model = ConstrainedGraphicalModel(hmm, mvr)

    results = sample(
        model,
        method="mvr_ffbs",
        evidence=observed,
        num_samples=6,
        rng=0,
        return_augmented=True,
    )

    T = len(observed)

    assert len(results.samples) == 6
    h2i = {h: i for i, h in enumerate(hmm.hidden_states)}
    for s in results.samples:
        assert len(s.states) == len(s.augmented) == T
        assert s.observed is None
        assert [e["hidden_index"] for e in s.augmented] == [h2i[h] for h in s.states]

        # The MVR is windowed, so it reports a mediation state only inside [1, 3].
        for t, entry in enumerate(s.augmented):
            assert entry["mvr_states"] == ({0: "ok"} if 1 <= t <= 3 else {})


@pytest.mark.parametrize(
    "kwargs, match",
    [
        ({"num_samples": 0}, "num_samples"),
        ({"num_samples": 1.5}, "num_samples"),
        ({"num_samples": True}, "num_samples"),
        ({"stop": 9}, "past the last observation"),
        ({"return_augmented": "yes"}, "return_augmented"),
    ],
)
def test_ffbs_rejects_bad_arguments(hmm, observed, kwargs, match):
    model = ConstrainedGraphicalModel(hmm)

    with pytest.raises(InvalidInputError, match=match):
        sample(model, method="mvr_ffbs", evidence=observed, **kwargs)


def test_sample_reports_infeasible_constraints(hmm, observed):
    mvrs = [
        make_forbid_mvr(hidden_states=hmm.hidden_states, forbidden_state=h)
        for h in hmm.hidden_states
    ]
    model = ConstrainedGraphicalModel(hmm, mvrs)

    results = sample(model, method="mvr_ffbs", evidence=observed)
    assert results.termination_condition == "infeasible"
    assert results.status == "ok"
    assert "No feasible augmented path" in results.termination_message


@pytest.mark.parametrize(
    "evidence, match",
    [
        ({-1: "o0"}, "non-negative ints"),
        ({"a": "o0"}, "non-negative ints"),
        ({}, "needs stop or at least one observation"),
    ],
)
def test_ffbs_rejects_bad_sparse_observations(hmm, evidence, match):
    with pytest.raises(InvalidInputError, match=match):
        sample(hmm, method="mvr_ffbs", evidence=evidence)


def test_ffbs_sparse_observations_with_a_later_stop(hmm):
    results = sample(hmm, method="mvr_ffbs", evidence={0: "o0", 2: "o1"}, stop=4)
    (states,) = results.states
    assert list(states) == [0, 1, 2, 3, 4]
    cut = sample(hmm, method="mvr_ffbs", evidence={0: "o0", 3: "o1"}, stop=1)
    assert list(cut.states[0]) == [0, 1]

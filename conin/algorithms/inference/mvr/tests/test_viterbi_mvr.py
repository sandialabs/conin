import itertools
import math

import numpy as np
import pytest

from conin.exceptions import InvalidInputError
from conin.constrained_models import ConstrainedGraphicalModel
from conin.graphical_models import HiddenMarkovModel
from conin.constraints.mvr import HomMVR, InhomMVR
from conin.algorithms.scoring import log_probability

# importorskip only catches ImportError; a broken torch install raises OSError.
try:
    import torch
except (ImportError, OSError) as exc:
    pytest.skip(f"torch not available: {exc}", allow_module_level=True)

from conin.algorithms.inference.mvr.viterbi import (  # noqa: E402
    _lattice_mvr_viterbi,
    _observed_log_emissions,
    _reachable_mvr_viterbi,
    _runs_on_reachable_lattice,
    mvr_viterbi,
)

# ===========================
# Helpers
# ===========================


def make_random_hmm(*, hidden_states, observable_states, seed=0):
    rng = np.random.default_rng(seed)

    num_hidden = len(hidden_states)
    num_observed = len(observable_states)

    start_vec = rng.random(num_hidden)
    start_vec = start_vec / start_vec.sum()

    transition_mat = rng.random((num_hidden, num_hidden))
    transition_mat = transition_mat / transition_mat.sum(axis=1, keepdims=True)

    emission_mat = rng.random((num_hidden, num_observed))
    emission_mat = emission_mat / emission_mat.sum(axis=1, keepdims=True)

    hmm = HiddenMarkovModel(
        start_probs={h: start_vec[i] for i, h in enumerate(hidden_states)},
        transition_probs={
            (h1, h2): transition_mat[i, j]
            for i, h1 in enumerate(hidden_states)
            for j, h2 in enumerate(hidden_states)
        },
        emission_probs={
            (h, o): emission_mat[i, j]
            for i, h in enumerate(hidden_states)
            for j, o in enumerate(observable_states)
        },
    )

    return hmm


def make_forbid_mvr(*, hidden_states, forbidden_state, time_range=None):
    """Homogeneous MVR rejecting any path that visits ``forbidden_state``."""
    mediation_states = ["ok", "violated"]

    return HomMVR(
        hidden_states=hidden_states,
        mediation_states=mediation_states,
        ini={h: ("violated" if h == forbidden_state else "ok") for h in hidden_states},
        upd={
            (m, h): ("violated" if m == "violated" or h == forbidden_state else "ok")
            for m in mediation_states
            for h in hidden_states
        },
        evl={"ok": True, "violated": False},
        time_range=time_range,
    )


def make_parity_mvr(*, hidden_states, target_state, time_range=None):
    """Homogeneous MVR accepting iff ``target_state`` occurs an even number of times."""
    mediation_states = ["even", "odd"]
    flip = {"even": "odd", "odd": "even"}

    return HomMVR(
        hidden_states=hidden_states,
        mediation_states=mediation_states,
        ini={h: ("odd" if h == target_state else "even") for h in hidden_states},
        upd={
            (m, h): (flip[m] if h == target_state else m)
            for m in mediation_states
            for h in hidden_states
        },
        evl={"even": True, "odd": False},
        time_range=time_range,
    )


def make_end_state_inhom_mvr(
    *, hidden_states, target_state, time_horizon, time_range=None
):
    """Inhomogeneous MVR accepting iff the final state of its window is ``target_state``."""
    mediation_states = [[f"t{t}_no", f"t{t}_yes"] for t in range(time_horizon + 1)]

    return InhomMVR(
        hidden_states=hidden_states,
        mediation_states=mediation_states,
        ini={h: ("t0_yes" if h == target_state else "t0_no") for h in hidden_states},
        upd=[
            {
                (m, h): (f"t{t + 1}_yes" if h == target_state else f"t{t + 1}_no")
                for m in mediation_states[t]
                for h in hidden_states
            }
            for t in range(time_horizon)
        ],
        evl=[{f"t{t}_no": False, f"t{t}_yes": True} for t in range(time_horizon + 1)],
        time_range=time_range,
    )


def mvr_accepts(mvr, hidden, T):
    """Reference semantics: initialize at ``a``, run to ``b``, evaluate at ``b``."""
    time_range = getattr(mvr, "_time_range", None)
    a, b = (0, T - 1) if time_range is None else tuple(time_range)

    is_inhom = isinstance(mvr, InhomMVR)

    m = mvr.ini[hidden[a]]

    for t in range(a + 1, b + 1):
        if is_inhom:
            m = mvr.upd[t - a - 1][(m, hidden[t])]
        else:
            m = mvr.upd[(m, hidden[t])]

    return mvr.evl[b - a][m] if is_inhom else mvr.evl[m]


def brute_force(hmm, mvrs, observed):
    """Exhaustive search over hidden sequences; returns ``(path, log_prob)``."""
    T = len(observed)
    best_path, best_score = None, -math.inf

    for path in itertools.product(hmm.hidden_states, repeat=T):
        if not all(mvr_accepts(mvr, path, T) for mvr in mvrs):
            continue

        score = log_probability(hmm, list(path), observed=observed)

        if score > best_score:
            best_path, best_score = list(path), score

    return best_path, best_score


@pytest.fixture
def hmm():
    return make_random_hmm(
        hidden_states=["A", "B", "C"],
        observable_states=["o0", "o1"],
        seed=7,
    )


@pytest.fixture
def observed():
    return ["o0", "o1", "o1", "o0", "o1"]


def assert_matches_brute_force(hmm, mvrs, observed):
    model = ConstrainedGraphicalModel(hmm, mvrs)
    expected_path, expected_score = brute_force(hmm, mvrs, observed)

    path, augmented, score = mvr_viterbi(
        model, observed, return_augmented=True, return_score=True
    )

    assert len(path) == len(observed)
    assert len(augmented) == len(observed)

    # The decoded path must be feasible and optimal, though not necessarily the
    # same optimal path brute force found when several are tied.
    assert all(mvr_accepts(mvr, path, len(observed)) for mvr in mvrs)
    assert log_probability(hmm, path, observed=observed) == pytest.approx(
        expected_score, abs=1e-4
    )
    assert score == pytest.approx(expected_score, abs=1e-4)

    return path, augmented, score


def test_viterbi_single_time_step(hmm):
    mvr = make_forbid_mvr(hidden_states=hmm.hidden_states, forbidden_state="B")
    path, _, _ = assert_matches_brute_force(hmm, [mvr], ["o1"])

    assert len(path) == 1
    assert path[0] != "B"


def test_viterbi_mvr_hidden_state_ordering_is_permuted(hmm, observed):
    permuted = list(reversed(hmm.hidden_states))
    assert permuted != hmm.hidden_states

    mvr = make_forbid_mvr(hidden_states=permuted, forbidden_state="B")
    path, _, _ = assert_matches_brute_force(hmm, [mvr], observed)

    assert "B" not in path


# ===========================
# Randomized cross-check
# ===========================


@pytest.mark.parametrize("seed", range(25))
def test_viterbi_random_instances_match_brute_force(seed):
    rng = np.random.default_rng(seed)

    hidden_states = [f"h{i}" for i in range(int(rng.integers(2, 4)))]
    observable_states = ["o0", "o1"]

    hmm = make_random_hmm(
        hidden_states=hidden_states,
        observable_states=observable_states,
        seed=seed,
    )

    T = int(rng.integers(1, 6))
    observed = [observable_states[rng.integers(2)] for _ in range(T)]

    mvrs = []

    for _ in range(int(rng.integers(0, 3))):
        time_range = None
        if rng.random() < 0.6:
            a = int(rng.integers(0, T))
            time_range = [a, int(rng.integers(a, T))]

        if rng.random() < 0.5:
            mvrs.append(
                make_forbid_mvr(
                    hidden_states=hidden_states,
                    forbidden_state=hidden_states[rng.integers(len(hidden_states))],
                    time_range=time_range,
                )
            )
        else:
            span = (T - 1) if time_range is None else (time_range[1] - time_range[0])
            mvrs.append(
                make_end_state_inhom_mvr(
                    hidden_states=hidden_states,
                    target_state=hidden_states[rng.integers(len(hidden_states))],
                    time_horizon=span + int(rng.integers(0, 2)),
                    time_range=time_range,
                )
            )

    expected_path, expected_score = brute_force(hmm, mvrs, observed)
    model = ConstrainedGraphicalModel(hmm, mvrs)

    if expected_path is None:
        with pytest.raises(InvalidInputError):
            mvr_viterbi(model, observed, return_augmented=False)
        return

    path, score = mvr_viterbi(
        model, observed, return_augmented=False, return_score=True
    )

    assert all(mvr_accepts(mvr, path, T) for mvr in mvrs)
    assert log_probability(hmm, path, observed=observed) == pytest.approx(
        expected_score, abs=1e-4
    )
    assert score == pytest.approx(expected_score, abs=1e-4)


# ===========================
# Score, options, and error handling
# ===========================


def test_viterbi_return_shapes(hmm, observed):
    mvr = make_forbid_mvr(hidden_states=hmm.hidden_states, forbidden_state="B")
    model = ConstrainedGraphicalModel(hmm, mvr)

    path = mvr_viterbi(model, observed, return_augmented=False)
    assert isinstance(path, list)

    path, score = mvr_viterbi(
        model, observed, return_augmented=False, return_score=True
    )
    assert isinstance(score, float)

    path, augmented = mvr_viterbi(model, observed)
    assert len(augmented) == len(observed)

    path, augmented, score = mvr_viterbi(model, observed, return_score=True)
    assert isinstance(score, float)


def test_viterbi_augmented_path_reports_mediation_states(hmm, observed):
    mvr = make_forbid_mvr(hidden_states=hmm.hidden_states, forbidden_state="B")
    model = ConstrainedGraphicalModel(hmm, mvr)

    path, augmented = mvr_viterbi(model, observed)

    for t, entry in enumerate(augmented):
        assert hmm.hidden_states[entry["hidden_index"]] == path[t]
        # The MVR is active throughout and must never enter "violated".
        assert entry["mvr_states"][0] == "ok"


def test_viterbi_augmented_path_omits_inactive_mvrs(hmm, observed):
    mvr = make_forbid_mvr(
        hidden_states=hmm.hidden_states,
        forbidden_state="B",
        time_range=[1, 3],
    )
    model = ConstrainedGraphicalModel(hmm, mvr)

    _, augmented = mvr_viterbi(model, observed)

    for t, entry in enumerate(augmented):
        if 1 <= t <= 3:
            assert 0 in entry["mvr_states"]
        else:
            assert entry["mvr_states"] == {}


def test_viterbi_raises_on_infeasible_constraints(hmm, observed):
    mvrs = [
        make_forbid_mvr(hidden_states=hmm.hidden_states, forbidden_state=h)
        for h in hmm.hidden_states
    ]
    model = ConstrainedGraphicalModel(hmm, mvrs)

    with pytest.raises(InvalidInputError, match="No feasible augmented path"):
        mvr_viterbi(model, observed, return_augmented=False)


def test_viterbi_rejects_time_range_beyond_horizon(hmm, observed):
    mvr = make_forbid_mvr(
        hidden_states=hmm.hidden_states,
        forbidden_state="B",
        time_range=[2, len(observed) + 3],
    )
    model = ConstrainedGraphicalModel(hmm, mvr)

    with pytest.raises(InvalidInputError, match="exceeds"):
        mvr_viterbi(model, observed, return_augmented=False)


def test_viterbi_rejects_inhom_mvr_with_too_short_horizon(hmm, observed):
    mvr = make_end_state_inhom_mvr(
        hidden_states=hmm.hidden_states,
        target_state="A",
        time_horizon=1,
        time_range=[0, 1],
    )
    # Widen the window past what the MVR's own horizon can support.
    mvr = mvr._replace(_time_range=[0, 4])
    model = ConstrainedGraphicalModel(hmm, mvr)

    with pytest.raises(InvalidInputError, match="time_horizon is too short"):
        mvr_viterbi(model, observed, return_augmented=False)


# ===========================
# Horizon and sparse observations
# ===========================


def as_obs_map(observed):
    """Normalize either observation form to a ``{time: label}`` map."""
    if isinstance(observed, dict):
        return dict(observed)
    return dict(enumerate(observed))


def score_path(hmm, path, obs_map):
    """Log probability of a hidden path, scoring only the times that are observed."""
    start, transition, emission = (
        hmm.representation("matvec").start_vec.tolist(),
        hmm.representation("matvec").transition_mat.tolist(),
        hmm.representation("matvec").emission_mat.tolist(),
    )
    idx = [hmm.representation("matvec").hidden_to_internal[h] for h in path]

    score = math.log(start[idx[0]])

    for t in range(1, len(idx)):
        score += math.log(transition[idx[t - 1]][idx[t]])

    for t, o in obs_map.items():
        score += math.log(
            emission[idx[t]][hmm.representation("matvec").observable_to_internal[o]]
        )

    return score


def brute_force_general(hmm, mvrs, observed, T):
    """Exhaustive search over a horizon, scoring only the times that are observed."""
    obs_map = as_obs_map(observed)

    best_path, best_score = None, -math.inf

    for path in itertools.product(hmm.hidden_states, repeat=T):
        if not all(mvr_accepts(mvr, path, T) for mvr in mvrs):
            continue

        score = score_path(hmm, path, obs_map)

        if score > best_score:
            best_path, best_score = list(path), score

    return best_path, best_score


@pytest.mark.parametrize("seed", range(6))
def test_viterbi_random_sparse_instances_match_brute_force(seed):
    rng = np.random.default_rng(1000 + seed)

    hmm = make_random_hmm(
        hidden_states=["A", "B", "C"],
        observable_states=["o0", "o1"],
        seed=seed,
    )

    T = int(rng.integers(2, 6))
    times = rng.permutation(T)[: int(rng.integers(0, T + 1))]
    sparse = {int(t): str(rng.choice(["o0", "o1"])) for t in times}

    mvrs = []
    if rng.random() < 0.6:
        time_range = None
        if rng.random() < 0.5:
            end = int(rng.integers(0, T))
            start = int(rng.integers(0, end + 1))
            time_range = [start, end]
        mvrs.append(
            make_forbid_mvr(
                hidden_states=hmm.hidden_states,
                forbidden_state=str(rng.choice(hmm.hidden_states)),
                time_range=time_range,
            )
        )

    model = ConstrainedGraphicalModel(hmm, mvrs)
    expected_path, expected_score = brute_force_general(hmm, mvrs, sparse, T)

    if expected_path is None:
        with pytest.raises(InvalidInputError):
            mvr_viterbi(model, sparse, time_horizon=T, return_augmented=False)
        return

    path, score = mvr_viterbi(
        model, sparse, time_horizon=T, return_augmented=False, return_score=True
    )

    # Compare on score rather than path: distinct paths can tie exactly.
    assert score == pytest.approx(expected_score, abs=1e-4)
    assert len(path) == T
    assert all(mvr_accepts(mvr, path, T) for mvr in mvrs)
    assert score_path(hmm, path, as_obs_map(sparse)) == pytest.approx(score, abs=1e-4)


@pytest.mark.parametrize(
    "observed_arg, horizon, message",
    [
        ({0: "o0"}, None, "time_horizon is required"),
        (["o0", "o1"], 1, "shorter than the observed"),
        ({7: "o0"}, 3, "outside the horizon"),
        ({}, 0, "positive integer"),
        ([], None, "nonempty"),
        (["o0", "not_an_observation"], None, "Unknown observable state"),
    ],
)
def test_viterbi_rejects_bad_horizon_or_observations(
    hmm, observed_arg, horizon, message
):
    model = ConstrainedGraphicalModel(hmm)

    with pytest.raises(InvalidInputError, match=message):
        mvr_viterbi(model, observed_arg, time_horizon=horizon)


def test_viterbi_rejects_inhom_mvr_too_short_for_extended_horizon(hmm, observed):
    # Fits len(observed) == 5, but not the extended horizon.
    mvr = make_end_state_inhom_mvr(
        hidden_states=hmm.hidden_states,
        target_state="A",
        time_horizon=len(observed) - 1,
    )
    model = ConstrainedGraphicalModel(hmm, mvr)

    mvr_viterbi(model, observed, return_augmented=False)

    with pytest.raises(InvalidInputError, match="time_horizon is too short"):
        mvr_viterbi(
            model, observed, time_horizon=len(observed) + 1, return_augmented=False
        )


# ===========================
# map_query(method="mvr_viterbi")
# ===========================


def test_map_query_method_mvr_viterbi_matches_the_function(hmm, observed):
    from conin.algorithms.inference import map_query

    mvr = make_forbid_mvr(hidden_states=hmm.hidden_states, forbidden_state="B")
    model = ConstrainedGraphicalModel(hmm, mvr)
    path, augmented, score = mvr_viterbi(
        model, observed, return_augmented=True, return_score=True
    )

    results = map_query(model, method="mvr_viterbi", evidence=observed)

    assert sorted(results) == [
        "solution",
        "solutions",
        "solvetime",
        "termination_condition",
    ]
    assert sorted(results.solution) == [
        "augmented",
        "log_potential",
        "solver_objective",
        "states",
    ]
    assert results.solution.states == path
    # log_potential is log P(hidden, observed) in float64; the MVR score is
    # accumulated from float32 log-weights.
    assert results.solution.log_potential == pytest.approx(score, abs=1e-4)
    assert results.solution.log_potential == pytest.approx(
        log_probability(hmm, path, observed=observed)
    )
    assert results.solution.solver_objective is None
    assert results.solution.augmented == augmented
    assert results.solutions == [results.solution]
    assert results.termination_condition == "ok"
    assert "B" not in results.solution.states


def test_map_query_mvr_viterbi_bare_hmm_is_viterbi(hmm, observed):
    from conin.algorithms.inference import map_query

    results = map_query(hmm, method="mvr_viterbi", evidence=observed)
    reference = map_query(hmm, method="viterbi", evidence=observed)
    assert results.solution.states == reference.solution.states
    assert results.solution.log_potential == pytest.approx(
        reference.solution.log_potential, abs=1e-4
    )


def test_map_query_mvr_viterbi_dict_evidence(hmm, observed):
    from conin.algorithms.inference import map_query

    mvr = make_parity_mvr(hidden_states=hmm.hidden_states, target_state="A")
    model = ConstrainedGraphicalModel(hmm, mvr)
    sparse = {0: observed[0], 3: observed[3]}

    # A dict is sparse observations; the horizon is stop + 1, or the last
    # observed time + 1.
    path, score = mvr_viterbi(
        model, sparse, time_horizon=4, return_augmented=False, return_score=True
    )
    results = map_query(model, method="mvr_viterbi", evidence=sparse)
    assert results.solution.states == dict(enumerate(path))
    # An unobserved time contributes its transition only, as in the MVR score.
    assert results.solution.log_potential == pytest.approx(score, abs=1e-4)

    path6, _ = mvr_viterbi(
        model, sparse, time_horizon=6, return_augmented=False, return_score=True
    )
    results6 = map_query(model, method="mvr_viterbi", evidence=sparse, stop=5)
    assert results6.solution.states == dict(enumerate(path6))


def test_map_query_mvr_viterbi_options(hmm, observed):
    from conin.algorithms.inference import map_query

    model = ConstrainedGraphicalModel(
        hmm, make_forbid_mvr(hidden_states=hmm.hidden_states, forbidden_state="C")
    )
    path, score = mvr_viterbi(
        model,
        observed,
        dtype=torch.float64,
        return_augmented=False,
        return_score=True,
    )
    results = map_query(
        model, method="mvr_viterbi", evidence=observed, dtype=torch.float64
    )
    assert results.solution.states == path
    assert results.solution.log_potential == pytest.approx(score, abs=1e-9)


def test_map_query_mvr_viterbi_errors(hmm, observed):
    from conin.algorithms.inference import map_query

    model = ConstrainedGraphicalModel(
        hmm, make_forbid_mvr(hidden_states=hmm.hidden_states, forbidden_state="B")
    )
    with pytest.raises(InvalidInputError, match="only be unrolled from start=0"):
        map_query(model, method="mvr_viterbi", evidence=observed, start=1)
    with pytest.raises(InvalidInputError, match="stop time or at least one"):
        map_query(model, method="mvr_viterbi", evidence={})
    # An infeasible lattice has no solution, as for the other methods (it
    # raised InvalidInputError, as mvr_viterbi still does).
    forbid_all = [
        make_forbid_mvr(hidden_states=hmm.hidden_states, forbidden_state=h)
        for h in hmm.hidden_states
    ]
    results = map_query(
        ConstrainedGraphicalModel(hmm, forbid_all),
        method="mvr_viterbi",
        evidence=observed,
    )
    assert results.solution is None and results.solutions == []
    assert results.termination_condition == "infeasible"


# ===========================
# Reachable-state (NumPy) path
# ===========================


def both_viterbis(model, observed):
    """The NumPy and torch searches on ``model``, each a result or ``None``."""
    repn = model.representation("mvr")
    matvec, mvrs = repn.matvec, list(repn.mvrs)
    table = _observed_log_emissions(matvec, observed, None)
    results = []

    for search in (
        lambda: _reachable_mvr_viterbi(matvec, mvrs, table, True),
        lambda: _lattice_mvr_viterbi(
            matvec,
            mvrs,
            table,
            dtype=torch.float64,
            device="cpu",
            return_augmented=True,
        ),
    ):
        try:
            results.append(search())
        except InvalidInputError:
            results.append(None)

    return results


@pytest.mark.parametrize("seed", range(40))
def test_reachable_viterbi_matches_the_torch_kernel(seed):
    rng = np.random.default_rng(seed)
    hidden_states = [f"h{i}" for i in range(int(rng.integers(2, 5)))]
    # Equal probabilities tie many paths, so the tie-breaking is compared too.
    hmm = make_random_hmm(
        hidden_states=hidden_states, observable_states=["o0", "o1"], seed=seed
    )
    if seed % 2:
        hmm = HiddenMarkovModel(
            start_probs={h: 1 / len(hidden_states) for h in hidden_states},
            transition_probs={
                (a, b): 1 / len(hidden_states)
                for a in hidden_states
                for b in hidden_states
            },
            emission_probs={(h, o): 0.5 for h in hidden_states for o in ["o0", "o1"]},
        )

    mvrs = []
    for _ in range(int(rng.integers(0, 4))):
        target = hidden_states[rng.integers(len(hidden_states))]
        make = make_forbid_mvr if rng.random() < 0.5 else make_parity_mvr
        if make is make_forbid_mvr:
            mvrs.append(make(hidden_states=hidden_states, forbidden_state=target))
        else:
            mvrs.append(make(hidden_states=hidden_states, target_state=target))

    T = int(rng.integers(1, 7))
    observed = [["o0", "o1"][i] for i in rng.integers(2, size=T)]
    model = ConstrainedGraphicalModel(hmm, mvrs)
    reachable, lattice = both_viterbis(model, observed)

    if lattice is None:
        assert reachable is None
        return

    hidden, augmented, score = reachable
    assert (hidden, augmented) == lattice[:2]
    assert score == pytest.approx(lattice[2], abs=1e-9)


def test_viterbi_with_many_mvrs_keeps_only_reachable_states(hmm, observed):
    # Forty copies of a two-state MVR: the full product has 3 * 2**40 augmented
    # states, of which 2 per hidden state are reachable.
    mvrs = [
        make_forbid_mvr(hidden_states=hmm.hidden_states, forbidden_state="B")
        for _ in range(40)
    ] + [make_parity_mvr(hidden_states=hmm.hidden_states, target_state="A")]

    path, augmented, score = mvr_viterbi(
        ConstrainedGraphicalModel(hmm, mvrs), observed, return_score=True
    )

    expected_path, expected_score = brute_force(hmm, mvrs[-2:], observed)
    assert path == expected_path
    assert score == pytest.approx(expected_score, abs=1e-9)
    assert all(len(entry["mvr_states"]) == 41 for entry in augmented)


def test_viterbi_uses_the_torch_kernel_outside_the_whole_horizon(hmm, observed):
    repn = ConstrainedGraphicalModel(
        hmm, make_forbid_mvr(hidden_states=hmm.hidden_states, forbidden_state="B")
    ).representation("mvr")
    windowed = ConstrainedGraphicalModel(
        hmm,
        make_forbid_mvr(
            hidden_states=hmm.hidden_states, forbidden_state="B", time_range=[1, 3]
        ),
    ).representation("mvr")
    inhom = ConstrainedGraphicalModel(
        hmm,
        make_end_state_inhom_mvr(
            hidden_states=hmm.hidden_states, target_state="A", time_horizon=4
        ),
    ).representation("mvr")

    def runs(repn, device="cpu"):
        return _runs_on_reachable_lattice(
            repn.matvec, list(repn.mvrs), len(observed), device
        )

    assert runs(repn)
    assert not runs(repn, device="meta")
    assert not runs(windowed)
    assert not runs(inhom)
    # An explicit window over the whole horizon is the default one.
    assert runs(
        ConstrainedGraphicalModel(
            hmm,
            make_forbid_mvr(
                hidden_states=hmm.hidden_states,
                forbidden_state="B",
                time_range=[0, len(observed) - 1],
            ),
        ).representation("mvr")
    )


def test_reachable_viterbi_names_the_time_the_lattice_died(hmm):
    hidden = hmm.hidden_states
    forbid_all = [
        make_forbid_mvr(hidden_states=hidden, forbidden_state=h) for h in hidden
    ]
    model = ConstrainedGraphicalModel(hmm, forbid_all)
    with pytest.raises(InvalidInputError, match="at time 0"):
        mvr_viterbi(model, ["o0", "o1"], return_augmented=False)

    # Only B is allowed, and the parity MVR accepts an even number of Bs, so
    # the lattice lives to the last time and dies there for an odd horizon.
    only_b = [
        make_forbid_mvr(hidden_states=hidden, forbidden_state=h) for h in ["A", "C"]
    ] + [make_parity_mvr(hidden_states=hidden, target_state="B")]
    model = ConstrainedGraphicalModel(hmm, only_b)
    assert mvr_viterbi(model, ["o0", "o1"], return_augmented=False) == ["B", "B"]
    with pytest.raises(InvalidInputError, match="at time 2"):
        mvr_viterbi(model, ["o0", "o1", "o0"], return_augmented=False)


# ===========================
# Log emission tables
# ===========================


def table_score(hmm, path, log_emissions):
    """Log start and transition probabilities of ``path`` plus its ``log_emissions``."""
    matvec = hmm.representation("matvec")
    idx = [matvec.hidden_to_internal[h] for h in path]

    with np.errstate(divide="ignore"):
        score = np.log(matvec.start_vec[idx[0]]) + log_emissions[0][idx[0]]
        for t in range(1, len(idx)):
            score += np.log(matvec.transition_mat[idx[t - 1], idx[t]])
            score += log_emissions[t][idx[t]]

    return float(score)


def brute_force_table(hmm, mvrs, log_emissions):
    """Exhaustive search scoring each time by ``log_emissions`` instead of emissions."""
    T = len(log_emissions)
    best_path, best_score = None, -math.inf

    for path in itertools.product(hmm.hidden_states, repeat=T):
        if not all(mvr_accepts(mvr, path, T) for mvr in mvrs):
            continue

        score = table_score(hmm, path, log_emissions)

        if score > best_score:
            best_path, best_score = list(path), score

    return best_path, best_score


@pytest.mark.parametrize("seed", range(20))
def test_viterbi_log_emissions_match_brute_force(seed):
    rng = np.random.default_rng(3000 + seed)
    hidden_states = ["A", "B", "C"]
    # A single observable state: the table is the whole emission term.
    hmm = make_random_hmm(
        hidden_states=hidden_states, observable_states=["y"], seed=seed
    )
    T = int(rng.integers(1, 6))
    log_emissions = rng.normal(size=(T, 3))
    log_emissions[rng.random((T, 3)) < 0.2] = -np.inf
    mvrs = [make_parity_mvr(hidden_states=hidden_states, target_state="A")]
    if seed % 2:
        # A window short of the horizon keeps the search in torch.
        mvrs.append(
            make_forbid_mvr(
                hidden_states=hidden_states,
                forbidden_state="B",
                time_range=[0, max(0, T - 2)],
            )
        )

    expected_path, expected_score = brute_force_table(hmm, mvrs, log_emissions)
    model = ConstrainedGraphicalModel(hmm, mvrs)

    if expected_path is None:
        with pytest.raises(InvalidInputError, match="No feasible augmented path"):
            mvr_viterbi(model, log_emissions=log_emissions)
        return

    path, score = mvr_viterbi(
        model,
        log_emissions=log_emissions,
        dtype=torch.float64,
        return_augmented=False,
        return_score=True,
    )
    assert all(mvr_accepts(mvr, path, T) for mvr in mvrs)
    assert table_score(hmm, path, log_emissions) == pytest.approx(
        expected_score, abs=1e-9
    )
    assert score == pytest.approx(expected_score, abs=1e-9)


@pytest.mark.parametrize("windowed", [False, True])
def test_viterbi_log_emissions_of_the_observations_change_nothing(
    hmm, observed, windowed
):
    time_range = [1, 3] if windowed else None
    model = ConstrainedGraphicalModel(
        hmm,
        make_forbid_mvr(
            hidden_states=hmm.hidden_states, forbidden_state="B", time_range=time_range
        ),
    )
    table = _observed_log_emissions(model.representation("mvr").matvec, observed, None)

    assert mvr_viterbi(model, log_emissions=table, return_score=True) == mvr_viterbi(
        model, observed, return_score=True
    )

    # A row of zeros is an unobserved time.
    sparse = {0: "o0", 3: "o1"}
    table = _observed_log_emissions(model.representation("mvr").matvec, sparse, 5)
    assert not table[[1, 2, 4]].any()
    assert mvr_viterbi(model, log_emissions=table.tolist()) == mvr_viterbi(
        model, sparse, time_horizon=5
    )


@pytest.mark.parametrize(
    "observed, log_emissions, time_horizon, match",
    [
        (None, None, None, "neither was given"),
        (["o0"], [[0.0, 0.0, 0.0]], None, "both was given"),
        (None, [0.0, 0.0, 0.0], None, r"shape \(T, 3\)"),
        (None, np.zeros((0, 3)), None, r"shape \(T, 3\)"),
        (None, np.zeros((2, 2)), None, r"got \(2, 2\)"),
        (None, [["a", "b", "c"]], None, "array of numbers"),
        (None, [[0.0, np.nan, 0.0]], None, "NaN or \\+inf"),
        (None, [[0.0, np.inf, 0.0]], None, "NaN or \\+inf"),
        (None, np.zeros((2, 3)), 3, "differs from the 2 rows"),
    ],
)
def test_viterbi_rejects_bad_log_emissions(
    hmm, observed, log_emissions, time_horizon, match
):
    with pytest.raises(InvalidInputError, match=match):
        mvr_viterbi(
            hmm, observed, log_emissions=log_emissions, time_horizon=time_horizon
        )


def test_map_query_mvr_viterbi_does_not_take_log_emissions(hmm, observed):
    from conin.algorithms.inference import map_query

    # map_query scores its solutions with the model's emissions.
    with pytest.raises(TypeError, match="log_emissions"):
        map_query(
            hmm,
            method="mvr_viterbi",
            evidence=observed,
            log_emissions=np.zeros((len(observed), 3)),
        )

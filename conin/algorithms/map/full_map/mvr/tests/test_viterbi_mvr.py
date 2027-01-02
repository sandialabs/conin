import itertools
import math
import re

import numpy as np
import pytest

from conin.algorithms.map import map_query
from conin.algorithms.map.results import MapQueryResults

from conin.constraints.mvr.tests.mvr_builders import (
    as_obs_map,
    make_end_state_inhom_mvr,
    make_forbid_mvr,
    make_parity_mvr,
    mvr_accepts,
    score_path,
)
from conin.exceptions import InvalidInputError
from conin.constrained_models import ConstrainedGraphicalModel
from conin.graphical_models import HiddenMarkovModel, random_hmm
from conin.algorithms.scoring import log_probability

# importorskip only catches ImportError; a broken torch install raises OSError.
try:
    import torch
except (ImportError, OSError) as exc:
    pytest.skip(f"torch not available: {exc}", allow_module_level=True)

from conin.algorithms.map.full_map.mvr.viterbi import (
    _lattice_mvr_viterbi,
    _reachable_mvr_viterbi,
    _mvr_viterbi,
    _runs_on_reachable_lattice,
)  # noqa: E402

# ===========================
# Helpers
# ===========================


def _viterbi(model, observed, stop=None):
    """``map_query(method="mvr_viterbi")``."""
    return map_query(model, method="mvr_viterbi", evidence=observed, stop=stop)


def solved(results):
    """The hidden path, augmented path and score of an ``"optimal"`` result."""
    assert results.termination_condition == "optimal"
    soln = results.solution
    # Dict evidence gives {time: state}.
    states = soln.states
    path = [states[t] for t in sorted(states)] if isinstance(states, dict) else states
    return list(path), soln.augmented, soln.log_potential


def assert_no_path(results, match="No feasible augmented path"):
    assert results.termination_condition == "infeasible_or_zero_probability"
    assert results.solutions == ()
    assert re.search(match, results.termination_message)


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
    return random_hmm(
        hidden_states=["A", "B", "C"],
        observable_states=["o0", "o1"],
        rng=7,
    )


@pytest.fixture
def observed():
    return ["o0", "o1", "o1", "o0", "o1"]


def assert_matches_brute_force(hmm, mvrs, observed):
    model = ConstrainedGraphicalModel(hmm, mvrs)
    expected_path, expected_score = brute_force(hmm, mvrs, observed)

    path, augmented, score = solved(_viterbi(model, observed))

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

    hmm = random_hmm(
        hidden_states=hidden_states,
        observable_states=observable_states,
        rng=seed,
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
        assert_no_path(_viterbi(model, observed))
        return

    path, _, score = solved(_viterbi(model, observed))

    assert all(mvr_accepts(mvr, path, T) for mvr in mvrs)
    assert log_probability(hmm, path, observed=observed) == pytest.approx(
        expected_score, abs=1e-4
    )
    assert score == pytest.approx(expected_score, abs=1e-4)


# ===========================
# Score, options, and error handling
# ===========================


def test_viterbi_returns_map_query_results(hmm, observed):
    mvr = make_forbid_mvr(hidden_states=hmm.hidden_states, forbidden_state="B")
    model = ConstrainedGraphicalModel(hmm, mvr)

    results = _viterbi(model, observed)
    assert isinstance(results, MapQueryResults)
    assert type(results.solution).__name__ == "MvrViterbiSolution"
    assert results.status == "ok"
    assert results.solve_time >= 0
    assert isinstance(results.solution.log_potential, float)
    assert len(results.solution.augmented) == len(observed)

    # map_query always decodes the augmented path; the algorithm can skip it.
    bare = _mvr_viterbi(model.representation("mvr"), observed, return_augmented=False)
    assert bare.solutions[0].fields["augmented"] is None
    assert list(bare.solutions[0].states) == results.solution.states


def test_viterbi_augmented_path_reports_mediation_states(hmm, observed):
    mvr = make_forbid_mvr(hidden_states=hmm.hidden_states, forbidden_state="B")
    model = ConstrainedGraphicalModel(hmm, mvr)

    path, augmented, _ = solved(_viterbi(model, observed))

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

    _, augmented, _ = solved(_viterbi(model, observed))

    for t, entry in enumerate(augmented):
        if 1 <= t <= 3:
            assert 0 in entry["mvr_states"]
        else:
            assert entry["mvr_states"] == {}


def test_viterbi_reports_infeasible_constraints(hmm, observed):
    mvrs = [
        make_forbid_mvr(hidden_states=hmm.hidden_states, forbidden_state=h)
        for h in hmm.hidden_states
    ]
    model = ConstrainedGraphicalModel(hmm, mvrs)

    assert_no_path(_viterbi(model, observed))


def test_viterbi_rejects_time_range_beyond_horizon(hmm, observed):
    mvr = make_forbid_mvr(
        hidden_states=hmm.hidden_states,
        forbidden_state="B",
        time_range=[2, len(observed) + 3],
    )
    model = ConstrainedGraphicalModel(hmm, mvr)

    with pytest.raises(InvalidInputError, match="exceeds"):
        _viterbi(model, observed)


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
        _viterbi(model, observed)


# ===========================
# Horizon and sparse observations
# ===========================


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

    hmm = random_hmm(
        hidden_states=["A", "B", "C"],
        observable_states=["o0", "o1"],
        rng=seed,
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
        assert_no_path(_viterbi(model, sparse, stop=T - 1))
        return

    path, _, score = solved(_viterbi(model, sparse, stop=T - 1))

    # Compare on score rather than path: distinct paths can tie exactly.
    assert score == pytest.approx(expected_score, abs=1e-4)
    assert len(path) == T
    assert all(mvr_accepts(mvr, path, T) for mvr in mvrs)
    assert score_path(hmm, path, as_obs_map(sparse)) == pytest.approx(score, abs=1e-4)


@pytest.mark.parametrize(
    "observed_arg, stop, message",
    [
        ({7: "o0"}, 2, "outside the horizon"),
        ({}, None, "stop time or at least one"),
        ([], None, "must not be empty"),
        # Checked by map_query, as for every HMM method.
        (
            ["o0", "not_an_observation"],
            None,
            r"Unknown state 'not_an_observation' of the evidence variable \('E', 1\)",
        ),
    ],
)
def test_viterbi_rejects_bad_horizon_or_observations(hmm, observed_arg, stop, message):
    model = ConstrainedGraphicalModel(hmm)

    with pytest.raises(InvalidInputError, match=message):
        _viterbi(model, observed_arg, stop=stop)


def test_viterbi_rejects_inhom_mvr_too_short_for_extended_horizon(hmm, observed):
    # Fits len(observed) == 5, but not the extended horizon.
    mvr = make_end_state_inhom_mvr(
        hidden_states=hmm.hidden_states,
        target_state="A",
        time_horizon=len(observed) - 1,
    )
    model = ConstrainedGraphicalModel(hmm, mvr)

    _viterbi(model, observed)

    # A stop past the observations needs them as {time: label}.
    with pytest.raises(InvalidInputError, match="time_horizon is too short"):
        _viterbi(model, dict(enumerate(observed)), stop=len(observed))


# ===========================
# map_query(method="mvr_viterbi")
# ===========================


def test_map_query_scores_the_path_on_the_model(hmm, observed):
    mvr = make_forbid_mvr(hidden_states=hmm.hidden_states, forbidden_state="B")
    model = ConstrainedGraphicalModel(hmm, mvr)
    results = map_query(model, method="mvr_viterbi", evidence=observed)
    path = results.solution.states
    # log_potential is log P(hidden, observed) in float64, not the float32
    # search score.
    assert results.solution.log_potential == pytest.approx(
        log_probability(hmm, path, observed=observed)
    )
    assert results.solution.solver_objective is None
    assert len(results.solution.augmented) == len(observed)
    assert results.solutions == (results.solution,)
    assert "B" not in path


def test_map_query_dict_evidence_keys_the_states_by_time(hmm, observed):
    mvr = make_parity_mvr(hidden_states=hmm.hidden_states, target_state="A")
    model = ConstrainedGraphicalModel(hmm, mvr)
    sparse = {0: observed[0], 3: observed[3]}
    # The horizon is the last observed time + 1, or stop + 1.
    assert sorted(
        map_query(model, method="mvr_viterbi", evidence=sparse).solution.states
    ) == [0, 1, 2, 3]
    results = map_query(model, method="mvr_viterbi", evidence=sparse, stop=5)
    assert sorted(results.solution.states) == list(range(6))


def test_map_query_takes_the_dtype(hmm, observed):
    model = ConstrainedGraphicalModel(
        hmm, make_forbid_mvr(hidden_states=hmm.hidden_states, forbidden_state="C")
    )
    expected = map_query(model, method="mvr_viterbi", evidence=observed)
    results = map_query(
        model, method="mvr_viterbi", evidence=observed, dtype=torch.float64
    )
    assert results.solution.states == expected.solution.states


def test_map_query_mvr_viterbi_errors(hmm, observed):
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
    assert results.solution is None and results.solutions == ()
    assert results.termination_condition == "infeasible_or_zero_probability"
    assert "No feasible augmented path" in results.termination_message


# ===========================
# Reachable-state (NumPy) path
# ===========================


def both_viterbis(model, observed):
    """The NumPy and torch searches on ``model``, each a result or ``None``."""
    repn = model.representation("mvr")
    matvec, mvrs = repn.matvec, list(repn.mvrs)
    results = []

    for search in (
        lambda: _reachable_mvr_viterbi(matvec, mvrs, observed, None, True),
        lambda: _lattice_mvr_viterbi(
            matvec,
            mvrs,
            observed,
            time_horizon=None,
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
    hmm = random_hmm(
        hidden_states=hidden_states, observable_states=["o0", "o1"], rng=seed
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

    path, augmented, score = solved(
        _viterbi(ConstrainedGraphicalModel(hmm, mvrs), observed)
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
            repn.matvec, list(repn.mvrs), observed, None, device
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
    assert_no_path(_viterbi(model, ["o0", "o1"]), "at time 0")

    # Only B is allowed, and the parity MVR accepts an even number of Bs, so
    # the lattice lives to the last time and dies there for an odd horizon.
    only_b = [
        make_forbid_mvr(hidden_states=hidden, forbidden_state=h) for h in ["A", "C"]
    ] + [make_parity_mvr(hidden_states=hidden, target_state="B")]
    model = ConstrainedGraphicalModel(hmm, only_b)
    results = _viterbi(model, ["o0", "o1"])
    assert results.solution.states == ["B", "B"]
    assert_no_path(_viterbi(model, ["o0", "o1", "o0"]), "at time 2")

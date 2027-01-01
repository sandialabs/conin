import contextlib
import itertools
import math

import numpy as np
import pytest

from conin.algorithms.map.results import MapQueryResults

from conin.constraints.mvr.tests.mvr_builders import (
    as_obs_map,
    make_end_state_inhom_mvr,
    make_forbid_mvr,
    make_parity_mvr,
    make_reach_mvr,
    mvr_accepts,
    mvr_window,
    score_path,
)
from conin.graphical_models import random_hmm
from conin.exceptions import InvalidInputError
from conin.constrained_models import ConstrainedGraphicalModel
from conin.constraints.mvr import InhomMVR

# importorskip only catches ImportError; a broken torch install raises OSError.
try:
    import torch  # noqa: F401
except (ImportError, OSError) as exc:
    pytest.skip(f"torch not available: {exc}", allow_module_level=True)

from conin.algorithms.map.full_map.mvr.marginal_map import (  # noqa: E402
    mvr_marginal_map,
)
from conin.algorithms.map.full_map import fmap_query  # noqa: E402

# ===========================
# Helpers
# ===========================


def solved(results):
    """The hidden path (in time order), augmented path and score."""
    assert results.termination_condition == "optimal"
    soln = results.solution
    assert list(soln.states) == sorted(soln.states)
    return list(soln.states.values()), soln.augmented, soln.log_potential


def assert_no_path(results):
    assert results.termination_condition == "infeasible_or_zero_probability"
    assert results.solutions == ()
    assert "No feasible augmented path" in results.termination_message


# ===========================
# Reference implementation
# ===========================


def mediation_at(mvr, hidden, T, s):
    """Mediation label of ``mvr`` at global time ``s``, or ``None`` if outside its window."""
    a, b = mvr_window(mvr, T)

    if not a <= s <= b:
        return None

    is_inhom = isinstance(mvr, InhomMVR)
    m = mvr.ini[hidden[a]]

    for t in range(a + 1, s + 1):
        m = mvr.upd[t - a - 1][(m, hidden[t])] if is_inhom else mvr.upd[(m, hidden[t])]

    return m


def make_constraint(shape, hidden_states, T, time_range=None):
    """One of the four constraint shapes, over ``hidden_states``."""
    if shape == "forbid":
        return make_forbid_mvr(
            hidden_states=hidden_states, forbidden_state="A", time_range=time_range
        )

    if shape == "parity":
        return make_parity_mvr(
            hidden_states=hidden_states, target_state="B", time_range=time_range
        )

    if shape == "reach":
        return make_reach_mvr(
            hidden_states=hidden_states, target_state="C", time_range=time_range
        )

    span = (T - 1) if time_range is None else (time_range[1] - time_range[0])

    return make_end_state_inhom_mvr(
        hidden_states=hidden_states,
        target_state="C",
        time_horizon=span,
        time_range=time_range,
    )


def brute_force_marginal_map(hmm, mvrs, observed, T, query_times):
    """Enumerate marginal MAP over augmented states, then project to hidden."""
    obs_map = as_obs_map(observed)
    groups = {}

    for path in itertools.product(hmm.hidden_states, repeat=T):
        if not all(mvr_accepts(mvr, path, T) for mvr in mvrs):
            continue

        key = tuple(
            (path[t], tuple(mediation_at(mvr, path, T, t) for mvr in mvrs))
            for t in query_times
        )
        groups[key] = groups.get(key, 0.0) + math.exp(score_path(hmm, path, obs_map))

    if not groups:
        return None, -math.inf

    best = max(groups, key=groups.get)

    return [hidden for hidden, _ in best], math.log(groups[best])


def assert_matches_brute_force(hmm, mvrs, observed, T, query_times):
    model = ConstrainedGraphicalModel(hmm, mvrs)

    expected_path, expected_score = brute_force_marginal_map(
        hmm, mvrs, observed, T, query_times
    )

    path, _, score = solved(
        mvr_marginal_map(
            model,
            observed,
            time_horizon=T,
            query_times=query_times,
            return_augmented=False,
        )
    )

    assert path == expected_path
    assert score == pytest.approx(expected_score, abs=1e-4)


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
# Agreement with brute force
# ===========================


@pytest.mark.parametrize(
    "query_times",
    # empty prefix, empty suffix, all three segments, adjacent + gap mix.
    [[0], [4], [1, 3], [0, 1, 4]],
)
def test_marginal_map_matches_brute_force(hmm, observed, query_times):
    assert_matches_brute_force(hmm, [], observed, len(observed), query_times)


@pytest.mark.parametrize("shape", ["forbid", "parity", "reach", "end_state"])
@pytest.mark.parametrize("query_times", [[0, 4], [1, 3], [0, 2, 4]])
def test_marginal_map_with_constraint_matches_brute_force(
    hmm, observed, shape, query_times
):
    # Parity and reach keep multiple mediation values live at query times.
    mvr = make_constraint(shape, hmm.hidden_states, len(observed))
    assert_matches_brute_force(hmm, [mvr], observed, len(observed), query_times)


def hidden_only_marginal_map(hmm, mvrs, observed, T, query_times):
    """The *other* query: group by hidden state alone, summing the mediation out."""
    obs_map = as_obs_map(observed)
    groups = {}

    for path in itertools.product(hmm.hidden_states, repeat=T):
        if not all(mvr_accepts(mvr, path, T) for mvr in mvrs):
            continue

        key = tuple(path[t] for t in query_times)
        groups[key] = groups.get(key, 0.0) + math.exp(score_path(hmm, path, obs_map))

    best = max(groups, key=groups.get)

    return list(best), math.log(groups[best])


@pytest.mark.parametrize("query_times", [[1, 3], [0, 2, 4]])
def test_marginal_map_maximizes_mediation_rather_than_summing_it(
    hmm, observed, query_times
):
    """Deliberate spec: mediation is maximized, not summed, at query times."""
    mvrs = [make_parity_mvr(hidden_states=hmm.hidden_states, target_state="B")]
    T = len(observed)
    model = ConstrainedGraphicalModel(hmm, mvrs)

    actual = solved(
        mvr_marginal_map(
            model,
            observed,
            time_horizon=T,
            query_times=query_times,
            return_augmented=False,
        )
    )[::2]

    augmented = brute_force_marginal_map(hmm, mvrs, observed, T, query_times)
    hidden_only = hidden_only_marginal_map(hmm, mvrs, observed, T, query_times)

    assert actual[0] == augmented[0]
    assert actual[1] == pytest.approx(augmented[1], abs=1e-4)

    # The two queries must not have collapsed into one another.
    assert actual[0] != hidden_only[0] or actual[1] != pytest.approx(
        hidden_only[1], abs=1e-4
    )


def test_marginal_map_mvr_window_entirely_inside_a_gap(hmm, observed):
    # Both ini and evl land on summed-out times, so the whole automaton runs
    # and is judged inside the transfer operator.
    mvr = make_forbid_mvr(
        hidden_states=hmm.hidden_states,
        forbidden_state="A",
        time_range=[1, 2],
    )
    assert_matches_brute_force(hmm, [mvr], observed, len(observed), [0, 3])


def test_marginal_map_mvr_window_inside_the_prefix(hmm, observed):
    # The window closes before the first query time, so evl is applied by the
    # forward prefix pass.
    mvr = make_forbid_mvr(
        hidden_states=hmm.hidden_states,
        forbidden_state="B",
        time_range=[0, 1],
    )
    assert_matches_brute_force(hmm, [mvr], observed, len(observed), [3, 4])


def test_marginal_map_mvr_window_inside_the_suffix(hmm, observed):
    # The window opens after the last query time, so the whole automaton is
    # handled by the backward suffix pass.
    mvr = make_forbid_mvr(
        hidden_states=hmm.hidden_states,
        forbidden_state="B",
        time_range=[3, 4],
    )
    assert_matches_brute_force(hmm, [mvr], observed, len(observed), [0, 1])


def test_marginal_map_two_constraints_over_a_gap(hmm, observed):
    mvrs = [
        make_forbid_mvr(hidden_states=hmm.hidden_states, forbidden_state="A"),
        make_forbid_mvr(
            hidden_states=hmm.hidden_states,
            forbidden_state="C",
            time_range=[0, 2],
        ),
    ]
    assert_matches_brute_force(hmm, mvrs, observed, len(observed), [0, 3])


@pytest.mark.parametrize("seed", range(6))
def test_marginal_map_random_instances_match_brute_force(seed):
    rng = np.random.default_rng(2000 + seed)

    hmm = random_hmm(
        hidden_states=["A", "B", "C"],
        observable_states=["o0", "o1"],
        rng=seed,
    )

    T = int(rng.integers(2, 6))
    observed = [str(rng.choice(["o0", "o1"])) for _ in range(T)]

    num_query = int(rng.integers(1, T + 1))
    query_times = sorted(int(t) for t in rng.permutation(T)[:num_query])

    mvrs = []
    if rng.random() < 0.7:
        end = int(rng.integers(0, T))
        start = int(rng.integers(0, end + 1))
        mvrs.append(
            make_constraint(
                str(rng.choice(["forbid", "parity", "reach", "end_state"])),
                hmm.hidden_states,
                T,
                time_range=[start, end],
            )
        )

    expected_path, _ = brute_force_marginal_map(hmm, mvrs, observed, T, query_times)

    if expected_path is None:
        model = ConstrainedGraphicalModel(hmm, mvrs)
        assert_no_path(
            mvr_marginal_map(
                model, observed, query_times=query_times, return_augmented=False
            )
        )
        return

    with pytest.warns(UserWarning) if num_query == T else contextlib.nullcontext():
        assert_matches_brute_force(hmm, mvrs, observed, T, query_times)


# ===========================
# Relationship to Viterbi
# ===========================


def test_marginal_map_over_all_times_equals_viterbi(hmm, observed):
    mvr = make_forbid_mvr(hidden_states=hmm.hidden_states, forbidden_state="A")
    model = ConstrainedGraphicalModel(hmm, mvr)

    expected = fmap_query(model, method="mvr_viterbi", evidence=observed).solution

    with pytest.warns(UserWarning, match="reduces to Viterbi"):
        actual = mvr_marginal_map(model, observed, return_augmented=False).solution

    assert list(actual.states.values()) == expected.states
    assert actual.log_potential == pytest.approx(expected.log_potential, abs=1e-4)


def test_marginal_map_differs_from_restricting_viterbi(hmm, observed):
    # Concrete witness that maximizing a marginal differs from restricting MAP.
    model = ConstrainedGraphicalModel(hmm)
    query_times = [0, 2, 4]

    viterbi_path = fmap_query(
        model, method="mvr_viterbi", evidence=observed
    ).solution.states
    restricted = [viterbi_path[t] for t in query_times]

    marginal_path, _, _ = solved(
        mvr_marginal_map(
            model, observed, query_times=query_times, return_augmented=False
        )
    )

    assert marginal_path != restricted
    assert (
        marginal_path
        == brute_force_marginal_map(hmm, [], observed, len(observed), query_times)[0]
    )


# ===========================
# Gap fast path
# ===========================


def test_bare_gap_matches_step_by_step_propagation(hmm):
    from conin.algorithms.map.full_map.mvr import marginal_map as mod

    sparse = {0: "o0", 5: "o1"}
    model = ConstrainedGraphicalModel(hmm)

    fast = solved(mvr_marginal_map(model, sparse, time_horizon=6, query_times=[0, 5]))

    # Disable the transition-power shortcut and redo it the general way.
    original = mod._gap_is_bare
    mod._gap_is_bare = lambda *args, **kwargs: False
    try:
        general = solved(
            mvr_marginal_map(model, sparse, time_horizon=6, query_times=[0, 5])
        )
    finally:
        mod._gap_is_bare = original

    assert fast[0] == general[0]
    assert fast[2] == pytest.approx(general[2], abs=1e-4)


# ===========================
# Output shape and validation
# ===========================


def test_marginal_map_augmented_path_reports_query_times(hmm, observed):
    mvr = make_forbid_mvr(
        hidden_states=hmm.hidden_states,
        forbidden_state="B",
        time_range=[2, 4],
    )
    model = ConstrainedGraphicalModel(hmm, mvr)
    query_times = [0, 2, 4]

    path, augmented, _ = solved(
        mvr_marginal_map(model, observed, query_times=query_times)
    )

    assert len(path) == len(query_times)
    assert [entry["time"] for entry in augmented] == query_times

    for entry in augmented:
        assert (
            hmm.hidden_states[entry["hidden_index"]]
            == path[query_times.index(entry["time"])]
        )
        # The MVR is inactive at time 0 and active from time 2 on.
        if entry["time"] == 0:
            assert entry["mvr_states"] == {}
        else:
            assert entry["mvr_states"][0] == "ok"


def test_marginal_map_unsorted_and_duplicate_query_times(hmm, observed):
    model = ConstrainedGraphicalModel(hmm)

    messy = mvr_marginal_map(
        model, observed, query_times=[4, 0, 2, 0], return_augmented=False
    )
    tidy = mvr_marginal_map(
        model, observed, query_times=[0, 2, 4], return_augmented=False
    )

    assert messy.solutions == tidy.solutions


@pytest.mark.parametrize(
    "query_times, message",
    [
        ([0, 99], "outside the horizon"),
        ([], "at least one time"),
        ([0, "two"], "must be an integer"),
    ],
)
def test_marginal_map_rejects_bad_query_times(hmm, observed, query_times, message):
    model = ConstrainedGraphicalModel(hmm)

    with pytest.raises(InvalidInputError, match=message):
        mvr_marginal_map(model, observed, query_times=query_times)


def test_marginal_map_reports_infeasible_constraints(hmm, observed):
    mvrs = [
        make_forbid_mvr(hidden_states=hmm.hidden_states, forbidden_state=h)
        for h in hmm.hidden_states
    ]
    model = ConstrainedGraphicalModel(hmm, mvrs)

    assert_no_path(
        mvr_marginal_map(model, observed, query_times=[0, 4], return_augmented=False)
    )


def test_gap_operator_allocation_failure_names_the_cause(hmm, observed):
    from conin.algorithms.map.full_map.mvr import marginal_map as mod

    mvr = make_forbid_mvr(hidden_states=hmm.hidden_states, forbidden_state="A")
    model = ConstrainedGraphicalModel(hmm, mvr)

    original = mod._sum_step
    mod._sum_step = lambda *args, **kwargs: (_ for _ in ()).throw(MemoryError())
    try:
        with pytest.raises(InvalidInputError, match="MVRs \\[0\\] span this gap"):
            mvr_marginal_map(
                model, observed, query_times=[0, 3], return_augmented=False
            )
    finally:
        mod._sum_step = original


def test_gap_operator_propagates_non_allocation_errors(hmm, observed):
    from conin.algorithms.map.full_map.mvr import marginal_map as mod

    mvr = make_forbid_mvr(hidden_states=hmm.hidden_states, forbidden_state="A")
    model = ConstrainedGraphicalModel(hmm, mvr)

    boom = RuntimeError("some unrelated shape bug")
    original = mod._sum_step
    mod._sum_step = lambda *args, **kwargs: (_ for _ in ()).throw(boom)
    try:
        with pytest.raises(RuntimeError, match="some unrelated shape bug"):
            mvr_marginal_map(
                model, observed, query_times=[0, 3], return_augmented=False
            )
    finally:
        mod._sum_step = original


def test_marginal_map_returns_fmap_query_results(hmm, observed):
    model = ConstrainedGraphicalModel(
        hmm, make_forbid_mvr(hidden_states=hmm.hidden_states, forbidden_state="B")
    )

    results = mvr_marginal_map(model, observed, query_times=[3, 1])
    assert isinstance(results, MapQueryResults)
    assert type(results.solution).__name__ == "MvrMarginalMapSolution"
    assert results.status == "ok"
    assert results.solve_time >= 0
    assert list(results.solution.states) == [1, 3]
    assert "B" not in results.solution.states.values()
    assert [entry["time"] for entry in results.solution.augmented] == [1, 3]

    bare = mvr_marginal_map(model, observed, query_times=[3, 1], return_augmented=False)
    assert bare.solution.augmented is None
    assert bare.solution.states == results.solution.states

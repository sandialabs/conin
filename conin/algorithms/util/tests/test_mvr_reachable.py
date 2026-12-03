import numpy as np
import pytest

from conin.algorithms.util.mvr_reachable import (
    fits_reachable_lattice,
    reachable_lattice,
    reachable_viterbi,
)
from conin.constraints.mvr import HomMVR, mvr_forbid_state, mvr_visit_state
from conin.exceptions import InfeasibleQueryError


class Hidden:
    hidden_states = [0, 1, 2]


def test_lattice_drops_the_states_that_cannot_accept():
    lattice = reachable_lattice([mvr_forbid_state(Hidden, [1])], 3)

    # Hidden state 1 sends the MVR to its rejecting sink, so it never appears.
    assert sorted(lattice.states[:, 0].tolist()) == [0, 2]
    assert lattice.accepting.all()
    assert sorted(lattice.initial.tolist()) == [0, 1]


def test_lattice_drops_states_the_mvrs_cannot_accept_from_together():
    # Each MVR alone can accept, but visiting 1 violates forbidding it.
    mvrs = [mvr_visit_state(Hidden, [1]), mvr_forbid_state(Hidden, [1])]
    lattice = reachable_lattice(mvrs, 3)

    assert len(lattice.states) == 0
    with pytest.raises(InfeasibleQueryError, match="at time 0"):
        reachable_viterbi(lattice, np.zeros(3), np.zeros((3, 3)), np.zeros((4, 3)))


def test_reachable_viterbi_scores_the_best_accepting_path():
    lattice = reachable_lattice([mvr_visit_state(Hidden, [2])], 3)
    log_emit = np.log(np.array([[0.9, 0.1, 0.1], [0.9, 0.1, 0.1], [0.9, 0.1, 0.2]]))
    log_trans = np.log(np.full((3, 3), 1 / 3))
    log_start = np.log(np.full(3, 1 / 3))

    path, score = reachable_viterbi(lattice, log_start, log_trans, log_emit)

    assert lattice.states[path, 0].tolist() == [0, 0, 2]
    assert score == pytest.approx(np.log(1 / 3) * 3 + np.log(0.9) * 2 + np.log(0.2))


def test_fits_reachable_lattice_bounds_the_flat_index():
    mvr = mvr_forbid_state(Hidden, [1])
    assert fits_reachable_lattice([mvr] * 30, 3)
    assert not fits_reachable_lattice([mvr] * 70, 3)


def test_reachable_viterbi_dies_where_no_edge_or_no_probability_is_left():
    log_start, log_trans = np.zeros(3), np.zeros((3, 3))

    # Accepting only at time 0: every move sends the MVR to its rejecting sink,
    # so the lattice has states but no edges.
    first_only = HomMVR(
        hidden_states=Hidden.hidden_states,
        mediation_states=["start", "moved"],
        ini={h: "start" for h in Hidden.hidden_states},
        upd={(m, h): "moved" for m in ["start", "moved"] for h in Hidden.hidden_states},
        evl={"start": True, "moved": False},
    )
    lattice = reachable_lattice([first_only], 3)
    assert len(lattice.src) == 0
    path, _ = reachable_viterbi(lattice, log_start, log_trans, np.zeros((1, 3)))
    assert len(path) == 1
    with pytest.raises(InfeasibleQueryError, match="at time 1"):
        reachable_viterbi(lattice, log_start, log_trans, np.zeros((2, 3)))

    # An observation no hidden state can emit kills the lattice at its time.
    lattice = reachable_lattice([mvr_visit_state(Hidden, [2])], 3)
    log_emit = np.zeros((4, 3))
    log_emit[2] = -np.inf
    with pytest.raises(InfeasibleQueryError, match="at time 2"):
        reachable_viterbi(lattice, log_start, log_trans, log_emit)

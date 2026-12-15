"""MVRs and HMM path helpers shared by the MVR tests of every layer.

They need neither torch nor an algorithm, so the tests of any package at or
above ``conin.constraints`` may use them.
"""

import math

from conin.constraints.mvr import HomMVR, InhomMVR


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


def make_reach_mvr(*, hidden_states, target_state, time_range=None, name=None):
    """Homogeneous MVR accepting once ``target_state`` has been seen; absorbing."""
    mediation_states = ["no", "yes"]

    return HomMVR(
        hidden_states=hidden_states,
        mediation_states=mediation_states,
        ini={h: ("yes" if h == target_state else "no") for h in hidden_states},
        upd={
            (m, h): ("yes" if m == "yes" or h == target_state else "no")
            for m in mediation_states
            for h in hidden_states
        },
        evl={"no": False, "yes": True},
        time_range=time_range,
        name=name,
    )


def mvr_window(mvr, T):
    """The window an MVR is enforced over, defaulting to the whole horizon."""
    time_range = getattr(mvr, "_time_range", None)

    return (0, T - 1) if time_range is None else tuple(time_range)

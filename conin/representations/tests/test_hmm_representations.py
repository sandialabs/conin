"""Tests for the HMM representations ("oracle", "recursive", "pyomo_network_flow", "mvr")."""

import copy
import itertools
import pickle

import munch
import numpy as np
import pyomo.environ as pyo
import pytest

import conin.examples.hidden_markov_model as tc
from conin.algorithms.feasibility import is_feasible
from conin.config import default_mip_solver
from conin.constrained_models import ConstrainedGraphicalModel
from conin.constraints import (
    OracleConstraint,
    RecursiveConstraint,
    mvr_constraint_fn,
    pyomo_constraint_fn,
    toulbar2_constraint_fn,
)
from conin.constraints.mvr import BaseMVR, InhomMVR, MVR_MatVecRepn, mvr_timerange
from conin.constraints.mvr.primitives import mvr_forbid_state, mvr_visit_state
from conin.exceptions import InvalidInputError
from conin.graphical_models import HiddenMarkovModel
from conin.representations.matvec import MatVecHMMRepresentation
from conin.representations.mvr import MVRHMMRepresentation
from conin.representations.oracle import OracleHMMRepresentation
from conin.representations.recursive import RecursiveHMMRepresentation
from conin.algorithms.sampling.oracle import rejection_sample_hidden
from conin.algorithms.sampling.unconstrained import generate_hidden
from conin.algorithms.inference.pyomo import ip_inference
from conin.algorithms.feasibility import partial_is_feasible
from conin.util import try_import

with try_import() as smoek_available:
    from conin import smoek_constraint_fn

needs_smoek = pytest.mark.skipif(not smoek_available, reason="smoek not installed")

# ---------------------------------------------------------------------
# "oracle"
# ---------------------------------------------------------------------


def _reference_is_feasible(cmodel, seq):
    """Reference check: every constraint on the external labels of ``seq``."""
    h2e = cmodel.model.hidden_states
    return all(c({t: h2e[h] for t, h in enumerate(seq)}) for c in cmodel.constraints)


def _reference_partial_is_feasible(cmodel, T, seq):
    h2e = cmodel.model.hidden_states
    states = {t: h2e[h] for t, h in enumerate(seq)}
    return all(c.partial_func(T, states) for c in cmodel.constraints)


def test_oracle_representation_class_and_attributes():
    cmodel = tc.create_chmm1_oracle()
    repn = cmodel.representation("oracle")
    assert isinstance(repn, OracleHMMRepresentation)
    assert repn.kind == "oracle"
    assert repn.model is cmodel.model
    assert isinstance(repn.hmm, MatVecHMMRepresentation)
    assert repn.hmm.model is cmodel.model
    # The user's constraints, not wrapped copies.
    assert repn.constraints is cmodel.constraints
    assert not hasattr(repn, "chmm")
    assert not hasattr(repn, "generate_hidden")


def test_oracle_matches_the_reference_checks():
    cmodel = tc.create_chmm1_oracle()
    repn = cmodel.representation("oracle")
    for seq in ([0] * 9, [0] * 11, [0] * 15, [0] * 10 + [1] * 5, [1] * 12):
        assert repn.is_feasible(seq) == _reference_is_feasible(cmodel, seq)
        assert repn.is_feasible(tuple(seq)) == _reference_is_feasible(cmodel, seq)
    for T, seq in ((9, [0] * 9), (100, [0] * 9), (100, [0] * 15), (12, [1] * 3)):
        assert repn.partial_is_feasible(T=T, seq=seq) == _reference_partial_is_feasible(
            cmodel, T, seq
        )


def test_oracle_agrees_with_is_feasible_on_external_labels():
    cmodel = tc.create_chmm1_oracle()
    repn = cmodel.representation("oracle")
    h2e = cmodel.model.hidden_states
    for seq in ([0] * 9, [0] * 11, [0] * 10 + [1] * 5, [1] * 12):
        assert repn.is_feasible(seq) == is_feasible(cmodel, [h2e[h] for h in seq])


def test_oracle_two_argument_predicates_get_the_constraint_data():
    seen = []

    def at_most_half_h0(states, data):
        seen.append(data)
        return sum(1 for v in states.values() if v == "h0") <= len(data.T) // 2

    hmm = tc.create_hmm1()
    cmodel = ConstrainedGraphicalModel(hmm, OracleConstraint(func=at_most_half_h0))
    repn = cmodel.representation("oracle")
    assert repn.is_feasible([0, 0, 1, 1])
    assert not repn.is_feasible([0, 0, 0, 1])
    assert seen[0] == munch.Munch(
        start=0,
        stop=3,
        T=[0, 1, 2, 3],
        hmm=munch.Munch(
            hidden_to_internal=hmm.representation("matvec").hidden_to_internal,
        ),
    )
    # The same answer as is_feasible.
    assert is_feasible(cmodel, ["h0", "h0", "h1", "h1"])
    assert not is_feasible(cmodel, ["h0", "h0", "h0", "h1"])


def test_oracle_without_constraints_accepts_everything():
    repn = ConstrainedGraphicalModel(tc.create_hmm1()).representation("oracle")
    assert repn.constraints == ()
    assert repn.is_feasible([0, 1, 0])
    assert repn.partial_is_feasible(T=10, seq=[0, 1])


def test_oracle_each_call_builds_a_new_representation():
    cmodel = tc.create_chmm1_oracle()
    assert cmodel.representation("oracle") is not cmodel.representation("oracle")


def test_oracle_checks_do_not_change_the_representation():
    cmodel = tc.create_chmm1_oracle()
    repn = cmodel.representation("oracle")
    before = dict(vars(repn))
    for seq in ([0] * 11, [1] * 12):
        repn.is_feasible(seq)
        repn.partial_is_feasible(T=20, seq=seq)
    assert vars(repn) == before


def _two_h1():
    @smoek_constraint_fn
    def two_h1(model, data):
        return sum(model.V("H", t, "h1") for t in data.T) >= 2

    return two_h1


@needs_smoek
def test_oracle_checks_smoek_constraints_on_complete_sequences():
    cmodel = ConstrainedGraphicalModel(tc.create_hmm1(), _two_h1())
    repn = cmodel.representation("oracle")
    h2i = repn.hmm.hidden_to_internal
    # Several lengths: the constraint is compiled for each one.
    for T in (1, 3, 4):
        for seq in itertools.product(["h0", "h1"], repeat=T):
            expected = seq.count("h1") >= 2
            assert repn.is_feasible([h2i[h] for h in seq]) == expected
            assert is_feasible(cmodel, list(seq)) == expected
    # No partial check: every prefix may still be completed.
    assert repn.partial_is_feasible(T=4, seq=[h2i["h0"]] * 3)
    assert partial_is_feasible(cmodel, T=4, seq=["h0"] * 4)


@needs_smoek
def test_oracle_combines_smoek_and_oracle_constraints():
    ends_in_h0 = OracleConstraint(
        func=lambda states: states[len(states) - 1] == "h0",
        partial_func=lambda T, states: len(states) < T or states[T - 1] == "h0",
    )
    cmodel = ConstrainedGraphicalModel(tc.create_hmm1(), [_two_h1(), ends_in_h0])
    assert cmodel.constraint_families == ("oracle", "smoek")
    repn = cmodel.representation("oracle")
    h2i = repn.hmm.hidden_to_internal
    for seq in itertools.product(["h0", "h1"], repeat=4):
        expected = seq.count("h1") >= 2 and seq[-1] == "h0"
        assert repn.is_feasible([h2i[h] for h in seq]) == expected
    # The oracle's partial check still prunes.
    assert not repn.partial_is_feasible(T=2, seq=[h2i["h0"], h2i["h1"]])


@needs_smoek
def test_oracle_rejects_smoek_constraints_on_the_observations():
    @smoek_constraint_fn
    def first_is_o0(model, data):
        return model.V("E", 0, "o0") == 1

    repn = ConstrainedGraphicalModel(tc.create_hmm1(), first_is_o0).representation(
        "oracle"
    )
    with pytest.raises(NotImplementedError, match="observed nodes"):
        repn.is_feasible([0, 1])


@needs_smoek
def test_rejection_sampling_with_smoek_constraints():
    cmodel = ConstrainedGraphicalModel(tc.create_hmm1(), _two_h1())
    for seed in range(5):
        assert rejection_sample_hidden(cmodel, 6, rng=seed).count("h1") >= 2


# ---------------------------------------------------------------------
# Rejection sampling
# ---------------------------------------------------------------------


def _reference_generate_hidden(cmodel, time_steps, rng, max_failures=1000):
    """Reference rejection sampler: resample until every constraint holds."""
    hmm = cmodel.model
    h2i = hmm.representation("matvec").hidden_to_internal
    hidden = [h2i[h] for h in generate_hidden(hmm, time_steps, rng=rng)]
    ctr = 0
    while not _reference_is_feasible(cmodel, hidden):
        hidden = [h2i[h] for h in generate_hidden(hmm, time_steps, rng=rng)]
        ctr += 1
        if ctr > max_failures:
            raise RuntimeError("failed")
    return [cmodel.model.hidden_states[h] for h in hidden]


@pytest.mark.parametrize("seed", [0, 3, 11])
def test_rejection_sampling_matches_the_reference(seed):
    cmodel = tc.create_chmm1_oracle()
    rng = np.random.default_rng(seed)
    expected = [_reference_generate_hidden(cmodel, 20, rng) for _ in range(3)]
    rng = np.random.default_rng(seed)
    new = [rejection_sample_hidden(cmodel, 20, rng=rng) for _ in range(3)]
    assert new == expected


def test_rejection_sampling_bare_hmm_is_unconstrained_sampling():
    hmm = tc.create_hmm1()
    expected = generate_hidden(hmm, 12, rng=5)
    assert rejection_sample_hidden(hmm, 12, rng=5) == expected
    assert (
        rejection_sample_hidden(ConstrainedGraphicalModel(hmm), 12, rng=5) == expected
    )


def test_rejection_sampling_gives_up_after_max_failures():
    never = OracleConstraint(func=lambda states: False)
    cmodel = ConstrainedGraphicalModel(tc.create_hmm1(), never)
    with pytest.raises(RuntimeError, match="4 samples were rejected"):
        rejection_sample_hidden(cmodel, 5, max_failures=3)


def test_rejection_sampling_rejects_other_families():
    with pytest.raises(InvalidInputError):
        rejection_sample_hidden(tc.create_chmm1_pyomo(), 5)
    with pytest.raises(InvalidInputError):
        rejection_sample_hidden(tc.create_chmm1_recursive(), 5)
    with pytest.raises(TypeError):
        rejection_sample_hidden("not a model", 5)


# ---------------------------------------------------------------------
# "recursive"
# ---------------------------------------------------------------------


def _count(name, h0="h0"):
    return RecursiveConstraint(
        initial=lambda h: int(h == h0),
        update=lambda n, h: n + int(h == h0),
        feasible=lambda n: n >= 1,
        feasible_partial=lambda n, t, T: n + (T - t) >= 1,
        name=name,
    )


def test_recursive_representation_combines_states_into_tuples():
    c1 = _count("has_h0", "h0")
    c2 = _count("has_h1", "h1")
    cmodel = ConstrainedGraphicalModel(tc.create_hmm1(), [c1, c2])
    repn = cmodel.representation("recursive")
    assert isinstance(repn, RecursiveHMMRepresentation)
    assert repn.kind == "recursive"
    assert repn.constraints is cmodel.constraints
    assert repn.model is cmodel.model

    s = repn.initial("h0")
    assert s == (1, 0)
    s = repn.update(s, "h0")
    assert s == (2, 0)
    assert not repn.feasible(s)
    assert repn.feasible_partial(s, 2, 3)
    assert not repn.feasible_partial(s, 2, 2)
    s = repn.update(s, "h1")
    assert s == (2, 1)
    assert repn.feasible(s)


def test_recursive_without_constraints():
    repn = ConstrainedGraphicalModel(tc.create_hmm1()).representation("recursive")
    assert repn.initial("h0") == ()
    assert repn.update((), "h1") == ()
    assert repn.feasible(())
    assert repn.feasible_partial((), 1, 5)


def test_recursive_default_feasible_partial_is_always_true():
    c = RecursiveConstraint(
        initial=lambda h: h, update=lambda s, h: h, feasible=lambda s: s == "h0"
    )
    assert c.feasible_partial("h1", 1, 5)
    assert c.name == "<lambda>"
    assert c.family == "recursive"


def test_recursive_constraint_rejects_non_callables():
    with pytest.raises(InvalidInputError):
        RecursiveConstraint(initial=1, update=lambda s, h: s, feasible=lambda s: True)
    with pytest.raises(InvalidInputError):
        RecursiveConstraint(
            initial=lambda h: 0,
            update=lambda s, h: s,
            feasible=lambda s: True,
            feasible_partial="no",
        )


def test_recursive_each_call_builds_a_new_representation():
    cmodel = tc.create_chmm1_recursive()
    assert cmodel.representation("recursive") is not cmodel.representation("recursive")


def test_recursive_rejects_other_families():
    with pytest.raises(InvalidInputError):
        tc.create_chmm1_oracle().representation("recursive")
    with pytest.raises(InvalidInputError):
        tc.create_chmm1_recursive().representation("oracle")


# ---------------------------------------------------------------------
# "pyomo_network_flow"
# ---------------------------------------------------------------------


def test_pyomo_network_flow_generates_the_constrained_model():
    repn = tc.create_chmm1_pyomo().representation("pyomo_network_flow")
    M, data = repn.create_model(observed=["o0"] * 15)
    assert isinstance(M.h0_lower, pyo.Constraint)
    assert isinstance(M.h0_upper, pyo.Constraint)
    assert data.hmm.Tmax == 15


def test_pyomo_network_flow_does_not_write_into_user_data():
    @pyomo_constraint_fn()
    def at_most_k_zeros(M, D):
        M.k_zeros = pyo.Constraint(expr=sum(M.V("H", t, "h0") for t in D.T) <= D.k)

    user_data = munch.Munch(k=1)
    cmodel = ConstrainedGraphicalModel(
        tc.create_hmm1(), at_most_k_zeros, data=user_data
    )
    repn = cmodel.representation("pyomo_network_flow")
    M, data = repn.create_model(observed=["o0"] * 5)

    assert pyo.value(M.k_zeros.upper) == 1
    assert "hmm" in data
    assert "hmm" not in user_data
    assert user_data == munch.Munch(k=1)


def test_pyomo_network_flow_one_repn_serves_several_queries():
    cmodel = tc.create_chmm1_pyomo()
    first = cmodel.representation("pyomo_network_flow")
    # Each query builds a fresh model and fresh per-query data.
    M1, d1 = first.create_model(observed=["o0"] * 5)
    M2, d2 = first.create_model(observed=["o0"] * 7)
    assert M1 is not M2 and d1 is not d2
    assert d1.hmm.Tmax == 5 and d2.hmm.Tmax == 7


@pytest.mark.skipif(not default_mip_solver, reason="No mip solver installed")
def test_ip_inference_uses_the_pyomo_network_flow_representation():
    results = ip_inference(
        hmm=tc.create_chmm1_pyomo(),
        observed=["o0"] * 15,
        solver=default_mip_solver,
    )
    assert results.solution.states == ["h1"] * 3 + ["h0"] * 12


# ---------------------------------------------------------------------
# "mvr"
# ---------------------------------------------------------------------


def _hmm(hidden_states=("a", "b", "c")):
    hidden_states = list(hidden_states)
    n = len(hidden_states)
    observable_states = ["o1", "o2"]
    return HiddenMarkovModel(
        start_probs={h: 1.0 / n for h in hidden_states},
        transition_probs={
            (h1, h2): 1.0 / n for h1 in hidden_states for h2 in hidden_states
        },
        emission_probs={(h, o): 0.5 for h in hidden_states for o in observable_states},
    )


def test_mvr_factories_and_prebuilt_mvrs():
    hmm = _hmm()
    data = {"state": "b"}
    calls = []

    @mvr_constraint_fn(name="visit")
    def visit(hidden_markov_model, d):
        calls.append((hidden_markov_model, d))
        return mvr_visit_state(hidden_markov_model, [d["state"]])

    prebuilt = mvr_forbid_state(hmm, ["a"])
    cmodel = ConstrainedGraphicalModel(hmm, [visit, prebuilt], data=data)
    repn = cmodel.representation("mvr")

    assert len(calls) == 1
    assert calls[0][0] is hmm and calls[0][1] is data
    assert isinstance(repn.mvrs, tuple)
    assert len(repn.mvrs) == 2
    assert all(isinstance(m, BaseMVR) for m in repn.mvrs)
    assert all(list(m.hidden_states) == hmm.hidden_states for m in repn.mvrs)
    assert repn.model is hmm


def test_mvr_mismatched_hidden_states_raise():
    hmm = _hmm()
    mvr = mvr_forbid_state(_hmm(("a", "b", "x")), ["a"])
    cmodel = ConstrainedGraphicalModel(hmm, mvr)
    with pytest.raises(
        InvalidInputError, match="Hidden states of constraint 0 do not match"
    ):
        cmodel.representation("mvr")


def test_mvr_prebuilt_mvrs_are_used_as_they_are():
    # MVRs are immutable, so the representation does not copy them.
    hmm = _hmm()
    prebuilt = mvr_forbid_state(hmm, ["a"])
    cmodel = ConstrainedGraphicalModel(hmm, prebuilt)
    first = cmodel.representation("mvr")
    assert first.mvrs[0] is prebuilt
    with pytest.raises(AttributeError, match="immutable"):
        first.mvrs[0]._time_range = [0, 3]
    assert mvr_timerange(first.mvrs[0], [0, 3]).time_range == [0, 3]
    assert prebuilt.time_range is None

    second = cmodel.representation("mvr")
    assert second is not first
    assert second.mvrs[0].time_range is None


def test_mvr_representation_attributes():
    hmm = _hmm()
    repn = ConstrainedGraphicalModel(hmm, mvr_forbid_state(hmm, ["a"])).representation(
        "mvr"
    )
    assert isinstance(repn, MVRHMMRepresentation)
    assert repn.kind == "mvr"
    assert repn.model is hmm
    assert not hasattr(repn, "chmm")
    assert not hasattr(repn, "hmm")


@pytest.mark.parametrize("model", ["bare", "empty"])
def test_mvr_representation_without_constraints(model):
    hmm = _hmm()
    cmodel = ConstrainedGraphicalModel(hmm) if model == "empty" else hmm
    repn = ConstrainedGraphicalModel.ensure(cmodel, HiddenMarkovModel).representation(
        "mvr"
    )
    assert repn.mvrs == ()
    assert repn.model is hmm


def test_mvr_representation_aligns_hidden_states_to_the_hmm():
    hmm = _hmm(("c", "a", "b"))  # internal order is sorted: a, b, c
    assert hmm.hidden_states == ["a", "b", "c"]
    mvr = mvr_forbid_state(hmm, ["a"])
    perm = [2, 0, 1]  # reordered axis -> mvr axis
    reordered = mvr._replace(
        hidden_states=["c", "a", "b"],
        _repn=MVR_MatVecRepn(
            ini_array=mvr.repn.ini_array[perm],
            upd_array=mvr.repn.upd_array[perm],
            evl_array=mvr.repn.evl_array,
        ),
    )

    repn = ConstrainedGraphicalModel(hmm, reordered).representation("mvr")
    (aligned,) = repn.mvrs
    assert aligned.hidden_states == ["a", "b", "c"]
    assert np.array_equal(aligned.repn.ini_array, mvr.repn.ini_array)
    assert np.array_equal(aligned.repn.upd_array, mvr.repn.upd_array)
    # the user's (deep-copied) MVR keeps its own order
    assert reordered.hidden_states == ["c", "a", "b"]


def test_mvr_representation_calls_factories_on_each_build():
    hmm = _hmm()
    calls = []

    @mvr_constraint_fn()
    def visit(hidden_markov_model):
        calls.append(hidden_markov_model)
        return mvr_visit_state(hidden_markov_model, ["b"])

    cmodel = ConstrainedGraphicalModel(hmm, visit)
    first = cmodel.representation("mvr")
    second = cmodel.representation("mvr")
    assert len(calls) == 2
    assert first.mvrs[0] is not second.mvrs[0]
    # a new HMM (as in learning) gets its own MVRs
    other = _hmm()
    assert cmodel.with_model(other).representation("mvr").model is other
    assert calls[-1] is other


def test_mvr_arrays_are_read_only():
    hmm = _hmm()
    repn = ConstrainedGraphicalModel(hmm, mvr_forbid_state(hmm, ["a"])).representation(
        "mvr"
    )
    arrays = repn.mvrs[0].repn
    for name in ("ini_array", "upd_array", "evl_array", "ini_idx", "next_idx"):
        array = getattr(arrays, name)
        assert not array.flags.writeable, name
        with pytest.raises(ValueError):
            array[...] = 0
    for restored in (copy.deepcopy(arrays), pickle.loads(pickle.dumps(arrays))):
        assert not restored.ini_array.flags.writeable
        assert not restored.upd_array.flags.writeable


def test_mvr_inhom_arrays_are_read_only():
    hmm = _hmm(("a", "b"))
    mvr = InhomMVR(
        hidden_states=["a", "b"],
        mediation_states=[[0], [0]],
        ini={"a": 0, "b": 0},
        upd=[{(0, "a"): 0, (0, "b"): 0}],
        evl=[{0: True}, {0: True}],
    )
    arrays = ConstrainedGraphicalModel(hmm, mvr).representation("mvr").mvrs[0].repn
    assert all(not a.flags.writeable for a in arrays.upd_array)
    assert all(not a.flags.writeable for a in arrays.evl_array)
    assert all(not a.flags.writeable for a in arrays.next_idx)


def test_mvr_matvec_repn_copies_its_inputs():
    ini = np.array([[1.0, 0.0], [0.0, 1.0]])
    upd = np.zeros((2, 2, 2))
    upd[:, 0, 0] = upd[:, 1, 1] = 1.0
    evl = np.array([1.0, 0.0])
    arrays = MVR_MatVecRepn(ini_array=ini, upd_array=upd, evl_array=evl)
    ini[0, 0] = 0.0  # the caller's array stays writeable and is not shared
    assert arrays.ini_array[0, 0] == 1.0


def test_mvr_representation_is_not_changed_by_mvr_timerange():
    hmm = _hmm()
    repn = ConstrainedGraphicalModel(hmm, mvr_forbid_state(hmm, ["a"])).representation(
        "mvr"
    )
    windowed = mvr_timerange(repn.mvrs[0], [1, 2])
    assert windowed.time_range == [1, 2]
    assert repn.mvrs[0].time_range is None


def test_mvr_other_families_raise():
    hmm = _hmm()
    cmodel = ConstrainedGraphicalModel(hmm, OracleConstraint(func=lambda seq: True))
    with pytest.raises(InvalidInputError) as excinfo:
        cmodel.representation("mvr")
    assert "('mvr', 'mvr')" in str(excinfo.value)


# ---------------------------------------------------------------------
# Unsupported (kind, family) pairs
# ---------------------------------------------------------------------


def test_unsupported_family_raises():
    @toulbar2_constraint_fn()
    def noop(M, D):
        pass

    cmodel = ConstrainedGraphicalModel(tc.create_hmm1(), noop)
    with pytest.raises(InvalidInputError) as excinfo:
        cmodel.representation("oracle")
    assert "('oracle', 'oracle')" in str(excinfo.value)


# ---------------------------------------------------------------------
# The unrolled HMM representations need a stop time (it was an assert)
# ---------------------------------------------------------------------


@pytest.mark.parametrize("kind", ["pyomo", "toulbar2", "variable_elimination"])
def test_unrolled_hmm_representations_need_a_stop_time(kind):
    cmodel = ConstrainedGraphicalModel(tc.create_hmm1())
    with pytest.raises(InvalidInputError, match="needs a stop time"):
        cmodel.representation(kind)


def test_network_flow_with_impossible_observations_raises():
    # No hidden state can emit "o2" (it was an assert).
    hmm = HiddenMarkovModel(
        start_probs={"h0": 1.0},
        transition_probs={("h0", "h0"): 1.0},
        emission_probs={("h0", "o0"): 1.0, ("h0", "o1"): 0.0},
    )
    repn = ConstrainedGraphicalModel(hmm).representation("pyomo_network_flow")
    with pytest.raises(InvalidInputError, match="No feasible transitions"):
        repn.create_model(observed=["o0", "o1"])

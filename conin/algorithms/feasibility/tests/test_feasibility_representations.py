"""is_feasible against the constraint representations (moved from the representation and constrained model tests)."""

import copy
import itertools

import munch
import pytest

from conin.constraints.library import state_count
import conin.examples.hidden_markov_model as tc
from conin.algorithms.feasibility import is_feasible
from conin.constrained_models import ConstrainedGraphicalModel
from conin.graphical_models import HiddenMarkovModel
from conin.constraints import (
    OracleConstraint,
)
from conin.algorithms.feasibility import partial_is_feasible
from conin.util import try_import
import conin.examples.dynamic_bayesian_network as dex
import conin.examples.hidden_markov_model as hex_
from conin.constraints import (
    FactorOracleConstraint,
)
from conin.examples.tests.builders import in_family

with try_import() as smoek_available:
    from conin import smoek_constraint_fn


needs_smoek = pytest.mark.skipif(not smoek_available, reason="smoek not installed")


def test_oracle_agrees_with_is_feasible_on_external_labels():
    cmodel = in_family(tc.sticky_h0_count_hmm(), "oracle")
    repn = cmodel.representation("oracle")
    h2e = cmodel.model.hidden_states
    for seq in ([0] * 9, [0] * 11, [0] * 10 + [1] * 5, [1] * 12):
        assert repn.is_feasible(seq) == is_feasible(cmodel, [h2e[h] for h in seq])


def _two_h1():
    @smoek_constraint_fn
    def two_h1(model, data):
        return sum(model.V("H", t, "h1") for t in data.T) >= 2

    return two_h1


def _dbn_fields(dbn_stop):
    return munch.Munch(start=0, stop=dbn_stop, T=list(range(dbn_stop + 1)))


def _hmm_fields(hmm, stop):
    return munch.Munch(
        start=0,
        stop=stop,
        T=list(range(stop + 1)),
        hmm=munch.Munch(
            hidden_to_internal=hmm.representation("matvec").hidden_to_internal,
        ),
    )


def _time_fields(data):
    return munch.Munch({k: data[k] for k in ("start", "stop", "T", "hmm") if k in data})


def test_dbn_is_feasible_sees_the_dbn_time_fields():
    seen = []

    def scope(data):
        seen.append(_time_fields(data))
        return [("A", 0)]

    dbn = dex.simple1_dbn()
    cmodel = ConstrainedGraphicalModel(
        dbn, FactorOracleConstraint(func=lambda s: True, nodes=scope)
    )
    assignment = {(n, t): 0 for n in ("A", "B") for t in range(3)}
    assert is_feasible(cmodel, assignment)
    assert seen == [_dbn_fields(2)]


def test_deepcopy_constrained_hmm_keeps_behaviour():
    chmm = in_family(tc.sticky_h0_count_hmm(), "oracle")
    c2 = copy.deepcopy(chmm)
    seq = ["h0"] * 11
    assert is_feasible(c2, seq) and is_feasible(chmm, seq)
    assert c2.model is not chmm.model


def test_is_feasible_gives_two_argument_predicates_the_constraint_data():
    def at_most_half_h0(states, data):
        return sum(1 for v in states.values() if v == "h0") <= len(data.T) // 2

    cmodel = ConstrainedGraphicalModel(
        tc.sticky_hmm(), OracleConstraint(func=at_most_half_h0)
    )
    assert is_feasible(cmodel, ["h0", "h0", "h1", "h1"])
    assert not is_feasible(cmodel, ["h0", "h0", "h0", "h1"])


@needs_smoek
def test_is_feasible_checks_smoek_constraints_on_complete_sequences():
    cmodel = ConstrainedGraphicalModel(tc.sticky_hmm(), _two_h1())
    for T in (1, 3, 4):
        for seq in itertools.product(["h0", "h1"], repeat=T):
            assert is_feasible(cmodel, list(seq)) == (seq.count("h1") >= 2)
    # No partial check: every prefix may still be completed.
    assert partial_is_feasible(cmodel, T=4, seq=["h0"] * 4)


def test_hmm_is_feasible_sees_the_hmm_time_fields():
    seen = []

    def record(states, data):
        seen.append(_time_fields(data))
        return True

    hmm = hex_.sticky_hmm()
    cmodel = ConstrainedGraphicalModel(hmm, OracleConstraint(func=record))
    is_feasible(cmodel, ["h0", "h1", "h0"])
    assert seen == [_hmm_fields(hmm, 2)]


def _num_zeros_hmm():
    p_stay, p_err = 0.6, 0.3
    return HiddenMarkovModel(
        start_probs={0: 0.5, 1: 0.5},
        transition_probs={
            (0, 0): p_stay,
            (0, 1): 1 - p_stay,
            (1, 0): 1 - p_stay,
            (1, 1): p_stay,
        },
        emission_probs={
            (0, 0): 1 - p_err,
            (0, 1): p_err,
            (1, 0): p_err,
            (1, 1): 1 - p_err,
        },
    )


def test_integer_states_feasibility():
    hmm = _num_zeros_hmm()
    chmm = ConstrainedGraphicalModel(hmm, state_count(0, exactly=10).to("oracle"))
    assert not is_feasible(chmm, [0] * 9)
    assert is_feasible(chmm, [0] * 10)
    assert not is_feasible(chmm, [0] * 11)

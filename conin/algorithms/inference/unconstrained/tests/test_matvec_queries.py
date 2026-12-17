"""Viterbi and A* on the matvec representation (moved from the representation tests)."""

import numpy as np
import pytest

import conin.examples.hidden_markov_model as tc
from conin.constrained_models import ConstrainedGraphicalModel
from conin.exceptions import InvalidInputError
from conin.graphical_models import HiddenMarkovModel
from conin.algorithms.inference.oracle import a_star
from conin.algorithms.inference.unconstrained import viterbi
from conin.algorithms.inference.unconstrained.viterbi_hmm import viterbi_
from conin.examples.tests.builders import in_family

ARRAYS = (
    "start_vec",
    "transition_mat",
    "emission_mat",
    "log_start_vec",
    "log_transition_mat",
    "log_emission_mat",
)


def _sparse_hmm():
    # Zeros in every array, and labels whose sorted order differs from the
    # insertion order.
    return HiddenMarkovModel(
        start_probs={"b": 1.0},
        transition_probs={("c", "a"): 1.0, ("b", "c"): 1.0, ("a", "a"): 1.0},
        emission_probs={
            ("c", "y"): 1.0,
            ("b", "x"): 0.25,
            ("b", "z"): 0.75,
            ("a", "z"): 1.0,
        },
    )


def test_one_representation_serves_several_queries():
    hmm = tc.three_state_hmm()
    repn = ConstrainedGraphicalModel(hmm).representation("matvec")
    before = {name: getattr(repn, name).copy() for name in ARRAYS}
    # h2 only emits o2 and never leaves, so o2 can only come last.
    observed = [
        hmm.representation("matvec").observable_to_internal[o]
        for o in ["o0", "o1"] * 3 + ["o2"]
    ]
    first = viterbi_(observed=observed, hmm=repn)
    second = viterbi_(observed=observed[:4], hmm=repn)
    again = viterbi_(observed=observed, hmm=repn)
    assert first.solutions == again.solutions and len(second.solutions[0].states) == 4
    for name in ARRAYS:
        assert np.array_equal(getattr(repn, name), before[name])


def test_viterbi_and_a_star_accept_an_unconstrained_constrained_model():
    hmm = _sparse_hmm()
    observed = ["x", "y", "z", "z", "z"]
    expected = viterbi(observed=observed, hmm=hmm)
    wrapped = viterbi(observed=observed, hmm=ConstrainedGraphicalModel(hmm))
    assert wrapped.solutions == expected.solutions
    assert expected.solution.states == ["b", "c", "a", "a", "a"]
    best = a_star(observed=observed, hmm=ConstrainedGraphicalModel(hmm))
    assert best.solution.states == expected.solution.states
    assert best.solution.log_potential == expected.solution.log_potential


def test_viterbi_rejects_constraints():
    cmodel = in_family(tc.sticky_h0_count_hmm(), "oracle")
    with pytest.raises(InvalidInputError, match="matvec"):
        viterbi(observed=["o0"] * 3, hmm=cmodel)

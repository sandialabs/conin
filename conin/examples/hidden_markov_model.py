"""Example hidden Markov models.

The builders return HMMs, or constrained HMMs (named after the constraint).
Each constrained example is one builder whose ``family`` argument chooses the
constraint family the constraints are written in; an unknown family raises
:class:`~conin.exceptions.InvalidInputError`.
"""

from collections.abc import Iterator
from typing import Any

import pyomo.environ as pe

from conin.constrained_models import ConstrainedGraphicalModel
from conin.constraints import (
    FactorOracleConstraint,
    OracleConstraint,
    RecursiveConstraint,
    pyomo_constraint_fn,
    smoek_constraint_fn,
    toulbar2_constraint_fn,
)
from conin.graphical_models import HiddenMarkovModel

from ._families import constraints_for


def deterministic_hmm() -> HiddenMarkovModel:
    """Two hidden states that move h0 -> h1 and stay there, each emitting one
    observation (h0 emits o0, h1 emits o1) with probability 1.
    """
    start_probs = {"h0": 1, "h1": 0}
    transition_probs = {
        ("h0", "h0"): 0,
        ("h0", "h1"): 1,
        ("h1", "h0"): 0,
        ("h1", "h1"): 1,
    }
    emission_probs = {
        ("h0", "o0"): 1,
        ("h0", "o1"): 0,
        ("h1", "o0"): 0,
        ("h1", "o1"): 1,
    }
    hmm = HiddenMarkovModel(
        start_probs=start_probs,
        transition_probs=transition_probs,
        emission_probs=emission_probs,
    )
    return hmm


def sticky_hmm() -> HiddenMarkovModel:
    """Two hidden states h0 and h1 that tend to stay (0.9 and 0.8) and two
    observations o0 and o1; h0 emits o0 more often (0.7), h1 emits o1 more
    often (0.6).
    """
    start_probs = {"h0": 0.4, "h1": 0.6}
    transition_probs = {
        ("h0", "h0"): 0.9,
        ("h0", "h1"): 0.1,
        ("h1", "h0"): 0.2,
        ("h1", "h1"): 0.8,
    }
    emission_probs = {
        ("h0", "o0"): 0.7,
        ("h0", "o1"): 0.3,
        ("h1", "o0"): 0.4,
        ("h1", "o1"): 0.6,
    }
    hmm = HiddenMarkovModel(
        start_probs=start_probs,
        transition_probs=transition_probs,
        emission_probs=emission_probs,
    )
    return hmm


def ranked_hmm() -> HiddenMarkovModel:
    """Two hidden states that never change and emit alike, so the solutions are
    ranked by the start probabilities.

    For any observations of length T, the best solution is h0 at every step,
    the second best h1 at every step, and every other one has probability 0.
    """
    start_probs = {"h0": 0.51, "h1": 0.49}
    transition_probs = {
        ("h0", "h0"): 1.0,
        ("h1", "h1"): 1.0,
    }
    emission_probs = {
        ("h0", "o0"): 0.7,
        ("h0", "o1"): 0.3,
        ("h1", "o0"): 0.7,
        ("h1", "o1"): 0.3,
    }
    hmm = HiddenMarkovModel(
        start_probs=start_probs,
        transition_probs=transition_probs,
        emission_probs=emission_probs,
    )
    return hmm


def three_state_hmm() -> HiddenMarkovModel:
    """``sticky_hmm`` with a third, absorbing hidden state h2 and a third
    observation o2.
    """
    start_probs = {"h0": 0.4, "h1": 0.6}
    transition_probs = {
        ("h0", "h0"): 0.8,
        ("h0", "h1"): 0.1,
        ("h0", "h2"): 0.1,
        ("h1", "h0"): 0.2,
        ("h1", "h1"): 0.7,
        ("h1", "h2"): 0.1,
        ("h2", "h2"): 1.0,
    }
    emission_probs = {
        ("h0", "o0"): 0.7,
        ("h0", "o1"): 0.3,
        ("h1", "o0"): 0.4,
        ("h1", "o1"): 0.6,
        ("h2", "o2"): 1.0,
    }
    hmm = HiddenMarkovModel(
        start_probs=start_probs,
        transition_probs=transition_probs,
        emission_probs=emission_probs,
    )
    return hmm


def ranked_three_state_hmm() -> HiddenMarkovModel:
    """Three hidden states whose solutions are ranked: h0 and h1 never change, and
    h2 moves to h0.

    For observations of length T, the best solution is h0 at every step, then
    h1 at every step, then h2 followed by h0, then h1, h2 followed by h0.
    """
    start_probs = {"h0": 0.6, "h1": 0.3, "h2": 0.1}
    transition_probs = {
        ("h0", "h0"): 1.0,
        ("h1", "h1"): 0.99,
        ("h1", "h2"): 0.01,
        ("h2", "h0"): 1.0,
    }
    emission_probs = {
        ("h0", "o0"): 0.7,
        ("h0", "o1"): 0.2,
        ("h0", "o2"): 0.1,
        ("h1", "o0"): 0.7,
        ("h1", "o1"): 0.2,
        ("h1", "o2"): 0.1,
        ("h2", "o0"): 0.7,
        ("h2", "o1"): 0.2,
        ("h2", "o2"): 0.1,
    }
    hmm = HiddenMarkovModel(
        start_probs=start_probs,
        transition_probs=transition_probs,
        emission_probs=emission_probs,
    )
    return hmm


def sticky_h0_count_hmm(family: str = "oracle") -> ConstrainedGraphicalModel:
    """``sticky_hmm`` where the number of h0 states is between 10 and 12.

    ``family`` is the constraint family: ``"oracle"``, ``"factor_oracle"``,
    ``"pyomo"``, ``"smoek"``, ``"toulbar2"`` or ``"recursive"`` (a
    :class:`~conin.constraints.RecursiveConstraint` counting the h0 states).
    """

    def oracle() -> Any:
        num_zeros_greater_than_nine = OracleConstraint(
            func=lambda states: sum(1 for v in states.values() if v == "h0") > 9,
            partial_func=lambda T, states: T
            - len(states)
            + sum(1 for v in states.values() if v == "h0")
            >= 10,
        )
        num_zeros_less_than_thirteen = OracleConstraint(
            func=lambda states: sum(1 for v in states.values() if v == "h0") < 13,
            partial_func=lambda T, states: sum(1 for v in states.values() if v == "h0")
            < 13,
        )
        constraints = [num_zeros_greater_than_nine, num_zeros_less_than_thirteen]

        return constraints

    def factor_oracle() -> Any:
        def nodes(data: Any) -> Iterator[Any]:
            for t in data.T:
                yield ("H", t)

        num_zeros_greater_than_nine = FactorOracleConstraint(
            func=lambda states: sum(1 for v in states.values() if v == "h0") > 9,
            nodes=nodes,
            name="num_zeros_greater_than_nine",
        )
        num_zeros_less_than_thirteen = FactorOracleConstraint(
            func=lambda states: sum(1 for v in states.values() if v == "h0") < 13,
            nodes=nodes,
            name="num_zeros_less_than_thirteen",
        )
        constraints = [num_zeros_greater_than_nine, num_zeros_less_than_thirteen]

        return constraints

    def pyomo() -> Any:
        @pyomo_constraint_fn()
        def num_zeros_greater_than_nine(M: Any, D: Any) -> None:
            M.h0_lower = pe.Constraint(expr=sum(M.V("H", t, "h0") for t in D.T) >= 10)

        @pyomo_constraint_fn()
        def num_zeros_less_than_thirteen(M: Any, D: Any) -> None:
            M.h0_upper = pe.Constraint(expr=sum(M.V("H", t, "h0") for t in D.T) <= 12)

        constraints = [num_zeros_greater_than_nine, num_zeros_less_than_thirteen]

        return constraints

    def smoek() -> Any:
        @smoek_constraint_fn()
        def num_zeros_greater_than_nine(M: Any, D: Any) -> Any:
            return sum(M.V("H", t, "h0") for t in D.T) >= 10

        @smoek_constraint_fn()
        def num_zeros_less_than_thirteen(M: Any, D: Any) -> Any:
            return sum(M.V("H", t, "h0") for t in D.T) <= 12

        constraints = [num_zeros_greater_than_nine, num_zeros_less_than_thirteen]

        return constraints

    def toulbar2() -> Any:
        @toulbar2_constraint_fn()
        def num_zeros_greater_than_nine(M: Any, D: Any) -> None:
            M.AddGeneralizedLinearConstraint([M.V("H", t, "h0") for t in D.T], ">=", 10)

        @toulbar2_constraint_fn()
        def num_zeros_less_than_thirteen(M: Any, D: Any) -> None:
            M.AddGeneralizedLinearConstraint([M.V("H", t, "h0") for t in D.T], "<=", 12)

        constraints = [num_zeros_greater_than_nine, num_zeros_less_than_thirteen]

        return constraints

    def recursive() -> Any:
        num_zeros = RecursiveConstraint(
            initial=lambda h: 1 if h == "h0" else 0,
            update=lambda n, h: n + 1 if h == "h0" else n,
            feasible=lambda n: 10 <= n <= 12,
            feasible_partial=lambda n, t, T: n + (T - t) >= 10 and n <= 12,
            name="num_zeros",
        )

        return num_zeros

    constraints = constraints_for(
        "sticky_h0_count_hmm",
        family,
        {
            "oracle": oracle,
            "factor_oracle": factor_oracle,
            "pyomo": pyomo,
            "smoek": smoek,
            "toulbar2": toulbar2,
            "recursive": recursive,
        },
    )
    return ConstrainedGraphicalModel(sticky_hmm(), constraints=constraints)


def ranked_h0_cap_hmm(family: str = "pyomo") -> ConstrainedGraphicalModel:
    """``ranked_hmm`` with at most 12 h0 states.

    ``family`` is ``"pyomo"`` or ``"smoek"``. For observations of length T >
    12, the only solution with nonzero probability is h1 at every step;
    otherwise the best is h0 at every step and the second best h1.
    """

    def pyomo() -> Any:
        @pyomo_constraint_fn()
        def num_zeros_less_than_thirteen(M: Any, D: Any) -> None:
            M.h0_upper = pe.Constraint(expr=sum(M.V("H", t, "h0") for t in D.T) <= 12)

        constraints = [num_zeros_less_than_thirteen]

        return constraints

    def smoek() -> Any:
        @smoek_constraint_fn()
        def num_zeros_less_than_thirteen(M: Any, D: Any) -> Any:
            return sum(M.V("H", t, "h0") for t in D.T) <= 12

        constraints = [num_zeros_less_than_thirteen]

        return constraints

    constraints = constraints_for(
        "ranked_h0_cap_hmm",
        family,
        {
            "pyomo": pyomo,
            "smoek": smoek,
        },
    )
    return ConstrainedGraphicalModel(ranked_hmm(), constraints=constraints)


def ranked_three_state_h1_cap_hmm(family: str = "pyomo") -> ConstrainedGraphicalModel:
    """``ranked_three_state_hmm`` with at most 12 h1 states.

    ``family`` is ``"pyomo"`` or ``"smoek"``. For observations of length T >
    12, the all-h1 solution is excluded and the others move up one place.
    """

    def pyomo() -> Any:
        @pyomo_constraint_fn()
        def num_ones_less_than_thirteen(M: Any, D: Any) -> None:
            M.h0_upper = pe.Constraint(expr=sum(M.V("H", t, "h1") for t in D.T) <= 12)

        constraints = [num_ones_less_than_thirteen]

        return constraints

    def smoek() -> Any:
        @smoek_constraint_fn()
        def num_ones_less_than_thirteen(M: Any, D: Any) -> Any:
            return sum(M.V("H", t, "h1") for t in D.T) <= 12

        constraints = [num_ones_less_than_thirteen]

        return constraints

    constraints = constraints_for(
        "ranked_three_state_h1_cap_hmm",
        family,
        {
            "pyomo": pyomo,
            "smoek": smoek,
        },
    )
    return ConstrainedGraphicalModel(ranked_three_state_hmm(), constraints=constraints)

from collections.abc import Iterator
from typing import Any

import pyomo.environ as pe
from conin.constraints import (
    OracleConstraint,
    FactorOracleConstraint,
    RecursiveConstraint,
)
from conin.constraints import (
    pyomo_constraint_fn,
    toulbar2_constraint_fn,
    smoek_constraint_fn,
)
from conin.constrained_models import ConstrainedGraphicalModel
from conin.graphical_models import HiddenMarkovModel

"""
This script has a collection of HMM test cases that can be used to
test conin capabilities.
"""


def create_hmm0() -> HiddenMarkovModel:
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


def create_hmm1() -> HiddenMarkovModel:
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


def create_hmm1_aos() -> HiddenMarkovModel:
    """
    Unconstrained HMM example for testing AOS capabilities.
    Designed so the known solutions should be well-ordered.

    For all observed state Lengths > 0, the follow behavior occurs:
    best sol should be h0*Length
    second best sol should be h1*Length
    all other sols should have prob 0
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


def create_hmm2() -> HiddenMarkovModel:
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


def create_hmm2_aos() -> HiddenMarkovModel:
    """
    Unconstrained HMM example for testing AOS capabilities.
    Designed so the known solutions should be well-ordered.

    For all observed state Lengths > 0, the follow behavior occurs:
    best sol is h0*length
    second best is h1*length
    third best is h2, h0*(length-1)
    fourth best is h1,h2, h0*(length-2)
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


def create_chmm1_oracle() -> ConstrainedGraphicalModel:
    hmm = create_hmm1()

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

    chmm = ConstrainedGraphicalModel(hmm, constraints=constraints)
    return chmm


def create_chmm1_oracle_ve() -> ConstrainedGraphicalModel:
    """Oracle CHMM with node-scoped constraints for variable elimination."""
    hmm = create_hmm1()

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

    chmm = ConstrainedGraphicalModel(hmm, constraints=constraints)
    return chmm


def create_chmm1_pyomo() -> ConstrainedGraphicalModel:
    hmm = create_hmm1()

    @pyomo_constraint_fn()
    def num_zeros_greater_than_nine(M: Any, D: Any) -> None:
        M.h0_lower = pe.Constraint(expr=sum(M.V("H", t, "h0") for t in D.T) >= 10)

    @pyomo_constraint_fn()
    def num_zeros_less_than_thirteen(M: Any, D: Any) -> None:
        M.h0_upper = pe.Constraint(expr=sum(M.V("H", t, "h0") for t in D.T) <= 12)

    constraints = [num_zeros_greater_than_nine, num_zeros_less_than_thirteen]

    chmm = ConstrainedGraphicalModel(hmm, constraints=constraints)
    return chmm


def create_chmm1_smoek() -> ConstrainedGraphicalModel:
    hmm = create_hmm1()

    @smoek_constraint_fn()
    def num_zeros_greater_than_nine(M: Any, D: Any) -> Any:
        return sum(M.V("H", t, "h0") for t in D.T) >= 10

    @smoek_constraint_fn()
    def num_zeros_less_than_thirteen(M: Any, D: Any) -> Any:
        return sum(M.V("H", t, "h0") for t in D.T) <= 12

    constraints = [num_zeros_greater_than_nine, num_zeros_less_than_thirteen]

    chmm = ConstrainedGraphicalModel(hmm, constraints=constraints)
    return chmm


def create_chmm1_pyomo_aos() -> ConstrainedGraphicalModel:
    """
    Constrained HMM example for testing AOS capabilities.
    Designed so the known solutions should be well-ordered.
    Modification of create_hmm1_aos to add constraints

    Based on observed state Lengths > 0, the follow behavior occurs:
    if length > 12, only sol with prob > 0 is h1*length
    if length <= 12, best sol h0*length, second best h1*length
    """
    hmm = create_hmm1_aos()

    @pyomo_constraint_fn()
    def num_zeros_less_than_thirteen(M: Any, D: Any) -> None:
        M.h0_upper = pe.Constraint(expr=sum(M.V("H", t, "h0") for t in D.T) <= 12)

    constraints = [num_zeros_less_than_thirteen]

    chmm = ConstrainedGraphicalModel(hmm, constraints=constraints)
    return chmm


def create_chmm1_smoek_aos() -> ConstrainedGraphicalModel:
    """
    Constrained HMM example for testing AOS capabilities.
    Designed so the known solutions should be well-ordered.
    Modification of create_hmm1_aos to add constraints

    Based on observed state Lengths > 0, the follow behavior occurs:
    if length > 12, only sol with prob > 0 is h1*length
    if length <= 12, best sol h0*length, second best h1*length
    """
    hmm = create_hmm1_aos()

    @smoek_constraint_fn()
    def num_zeros_less_than_thirteen(M: Any, D: Any) -> Any:
        return sum(M.V("H", t, "h0") for t in D.T) <= 12

    constraints = [num_zeros_less_than_thirteen]

    chmm = ConstrainedGraphicalModel(hmm, constraints=constraints)
    return chmm


def create_chmm2_pyomo_aos() -> ConstrainedGraphicalModel:
    """
    Constrained HMM example for testing AOS capabilities.
    Designed so the known solutions should be well-ordered.
    Modification of create_hmm2_aos to add constraints

    Based on observed state Lengths, the follow behavior occurs:
    if length > 12, second best can't happen, move sols up one
    best sol is h0*length
    second best is h1*length,
    third best is h2, h0*(length-1)
    fourth best is h1,h2, h0*(length-2)
    """
    hmm = create_hmm2_aos()

    @pyomo_constraint_fn()
    def num_ones_less_than_thirteen(M: Any, D: Any) -> None:
        M.h0_upper = pe.Constraint(expr=sum(M.V("H", t, "h1") for t in D.T) <= 12)

    constraints = [num_ones_less_than_thirteen]

    chmm = ConstrainedGraphicalModel(hmm, constraints=constraints)
    return chmm


def create_chmm2_smoek_aos() -> ConstrainedGraphicalModel:
    """
    Constrained HMM example for testing AOS capabilities.
    Designed so the known solutions should be well-ordered.
    Modification of create_hmm2_aos to add constraints

    Based on observed state Lengths, the follow behavior occurs:
    if length > 12, second best can't happen, move sols up one
    best sol is h0*length
    second best is h1*length,
    third best is h2, h0*(length-1)
    fourth best is h1,h2, h0*(length-2)
    """
    hmm = create_hmm2_aos()

    @smoek_constraint_fn()
    def num_ones_less_than_thirteen(M: Any, D: Any) -> Any:
        return sum(M.V("H", t, "h1") for t in D.T) <= 12

    constraints = [num_ones_less_than_thirteen]

    chmm = ConstrainedGraphicalModel(hmm, constraints=constraints)
    return chmm


def create_chmm1_toulbar2() -> ConstrainedGraphicalModel:
    hmm = create_hmm1()

    @toulbar2_constraint_fn()
    def num_zeros_greater_than_nine(M: Any, D: Any) -> None:
        M.AddGeneralizedLinearConstraint([M.V("H", t, "h0") for t in D.T], ">=", 10)

    @toulbar2_constraint_fn()
    def num_zeros_less_than_thirteen(M: Any, D: Any) -> None:
        M.AddGeneralizedLinearConstraint([M.V("H", t, "h0") for t in D.T], "<=", 12)

    constraints = [num_zeros_greater_than_nine, num_zeros_less_than_thirteen]

    chmm = ConstrainedGraphicalModel(hmm, constraints=constraints)
    return chmm


def create_chmm1_recursive(lb: int = 10, ub: int = 12) -> ConstrainedGraphicalModel:
    """Recursive CHMM: the number of ``"h0"`` states is between ``lb`` and ``ub``.

    The same condition as :func:`create_chmm1_oracle` (with the defaults),
    written as a :class:`~conin.constraints.RecursiveConstraint` for
    :func:`conin.algorithms.inference.recursive.recursive_a_star`.  The state is the
    number of ``"h0"`` states so far.
    """
    hmm = create_hmm1()

    num_zeros = RecursiveConstraint(
        initial=lambda h: 1 if h == "h0" else 0,
        update=lambda n, h: n + 1 if h == "h0" else n,
        feasible=lambda n: lb <= n <= ub,
        feasible_partial=lambda n, t, T: n + (T - t) >= lb and n <= ub,
        name="num_zeros",
    )

    chmm = ConstrainedGraphicalModel(hmm, num_zeros)
    return chmm

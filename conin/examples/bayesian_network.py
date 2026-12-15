"""Example Bayesian networks.

The builders return networks, or constrained networks (named after the
constraint). Each constrained example is one builder whose ``family`` argument
chooses the constraint family the constraints are written in; an unknown family
raises :class:`~conin.exceptions.InvalidInputError`.
"""

import itertools
from typing import Any

import pyomo.environ as pyo

from conin.constrained_models import ConstrainedGraphicalModel
from conin.constraints import (
    oracle_constraint_fn,
    pyomo_constraint_fn,
    smoek_constraint_fn,
    toulbar2_constraint_fn,
)
from conin.graphical_models import DiscreteBayesianNetwork, DiscreteCPD
from conin.util import try_import

from ._families import constraints_for

with try_import() as smoek_available:
    import smoek as smk

#: The number of A nodes of ``wide_bn``.
WIDE_N = 10


def cancer_bn() -> DiscreteBayesianNetwork:
    """The cancer network: Pollution and Smoker cause Cancer, which causes Xray
    and Dyspnoea. All nodes are binary.

    The MAP solution is Pollution=0, Smoker=1, Cancer=1, Xray=1, Dyspnoea=1.
    """
    states = {
        "Cancer": [0, 1],
        "Dyspnoea": [0, 1],
        "Pollution": [0, 1],
        "Smoker": [0, 1],
        "Xray": [0, 1],
    }

    # Step 2: Define the CPDs.
    cpd_poll = DiscreteCPD(node="Pollution", values=[0.9, 0.1])
    cpd_smoke = DiscreteCPD(node="Smoker", values=[0.3, 0.7])
    cpd_cancer = DiscreteCPD(
        node="Cancer",
        parents=["Smoker", "Pollution"],
        values={
            (0, 0): [0.03, 0.97],
            (0, 1): [0.05, 0.95],
            (1, 0): [0.001, 0.999],
            (1, 1): [0.02, 0.98],
        },
    )
    cpd_xray = DiscreteCPD(
        node="Xray",
        parents=["Cancer"],
        values={0: [0.9, 0.1], 1: [0.2, 0.8]},
    )
    cpd_dysp = DiscreteCPD(
        node="Dyspnoea",
        parents=["Cancer"],
        values={0: [0.65, 0.35], 1: [0.3, 0.7]},
    )

    cancer_model = DiscreteBayesianNetwork(
        states=states, cpds=[cpd_poll, cpd_smoke, cpd_cancer, cpd_xray, cpd_dysp]
    )

    return cancer_model


def cancer_dyspnoea_xray_differ_bn(family: str = "pyomo") -> ConstrainedGraphicalModel:
    """``cancer_bn`` with the constraint that Dyspnoea and Xray differ.

    ``family`` is the constraint family: ``"pyomo"``, ``"smoek"``,
    ``"toulbar2"`` or ``"factor_oracle"``. The MAP solution is Pollution=0,
    Smoker=1, Cancer=1, Xray=1, Dyspnoea=0.
    """

    def pyomo() -> Any:
        @pyomo_constraint_fn()
        def constraints(model: Any) -> None:
            model.c = pyo.ConstraintList()
            model.c.add(model.V("Dyspnoea", 1) + model.V("Xray", 1) <= 1)
            model.c.add(model.V("Dyspnoea", 0) + model.V("Xray", 0) <= 1)

        return constraints

    def smoek() -> Any:
        @smoek_constraint_fn()
        def constraints(model: Any) -> Any:
            return [
                model.V("Dyspnoea", 1) + model.V("Xray", 1) <= 1,
                model.V("Dyspnoea", 0) + model.V("Xray", 0) <= 1,
            ]

        return constraints

    def factor_oracle() -> Any:
        @oracle_constraint_fn(nodes=["Dyspnoea", "Xray"])
        def constraints(states: Any) -> bool:
            return states["Dyspnoea"] != states["Xray"]

        return constraints

    def toulbar2() -> Any:
        @toulbar2_constraint_fn()
        def constraints(M: Any) -> None:
            M.AddGeneralizedLinearConstraint(
                [M.V("Dyspnoea", 1), M.V("Xray", 1)], "<=", 1
            )
            M.AddGeneralizedLinearConstraint(
                [M.V("Dyspnoea", 0), M.V("Xray", 0)], "<=", 1
            )

        return constraints

    constraints = constraints_for(
        "cancer_dyspnoea_xray_differ_bn",
        family,
        {
            "pyomo": pyomo,
            "smoek": smoek,
            "factor_oracle": factor_oracle,
            "toulbar2": toulbar2,
        },
    )
    return ConstrainedGraphicalModel(cancer_bn(), constraints=constraints)


def simple1_bn() -> DiscreteBayesianNetwork:
    """Two binary nodes, A and its child B.

    The MAP solution is A=0, B=1.
    """
    cpd_A = DiscreteCPD(node="A", values=[0.9, 0.1])
    cpd_B = DiscreteCPD(
        node="B",
        parents=["A"],
        values={0: [0.2, 0.8], 1: [0.9, 0.1]},
    )
    G = DiscreteBayesianNetwork(states={"A": [0, 1], "B": [0, 1]}, cpds=[cpd_A, cpd_B])
    return G


def dbda_5_1_bn() -> DiscreteBayesianNetwork:
    """The model of exercise 5.1 in "Doing Bayesian Data Analysis" by John K.
    Kruschke: https://sites.google.com/site/doingbayesiandataanalysis/exercises

    The MAP solution is disease-state=1, test-result1=1, test-result2=1.
    """
    p_disease_present = 0.001
    p_test_positive_given_disease_present = 0.99
    p_test_positive_given_disease_absent = 0.05

    model_states = {
        "disease-state": [0, 1],
        "test-result1": [0, 1],
        "test-result2": [0, 1],
    }

    disease_state_CPD = DiscreteCPD(
        node="disease-state",
        values=[p_disease_present, 1.0 - p_disease_present],
    )

    test_result_CPD_1 = DiscreteCPD(
        node="test-result1",
        parents=["disease-state"],
        values={
            0: [
                p_test_positive_given_disease_present,
                1 - p_test_positive_given_disease_present,
            ],
            1: [
                p_test_positive_given_disease_absent,
                1 - p_test_positive_given_disease_absent,
            ],
        },
    )

    test_result_CPD_2 = DiscreteCPD(
        node="test-result2",
        parents=["disease-state"],
        values={
            0: [
                p_test_positive_given_disease_present,
                1 - p_test_positive_given_disease_present,
            ],
            1: [
                p_test_positive_given_disease_absent,
                1 - p_test_positive_given_disease_absent,
            ],
        },
    )

    model = DiscreteBayesianNetwork(
        states=model_states,
        cpds=[disease_state_CPD, test_result_CPD_1, test_result_CPD_2],
    )

    return model


def holmes_bn() -> DiscreteBayesianNetwork:
    """Adapted from Lecture Notes by Alice Gao.

    W - Does Watson call Holmes?
    G - Does Gibbon call Holmes?
    A - Does Alarm go off?
    B - Does a burglary happen?
    E - Does an earthquake happen?
    R - Does he hear about an earthquake on the radio?

    A. Gao. "Lecture 13: Variable Elimination Algorithm", 2021.
    https://cs.uwaterloo.ca/~a23gao/cs486686_f18/schedule.shtml

    The MAP solution is A=-a, B=-b, E=-e, G=-g, R=r, W=-w.
    """
    g_states = {
        "W": ["w", "-w"],
        "G": ["g", "-g"],
        "A": ["a", "-a"],
        "B": ["b", "-b"],
        "E": ["e", "-e"],
        "R": ["r", "-r"],
    }

    cpd_E = DiscreteCPD(node="E", values={"e": 0.0003, "-e": 0.9997})
    cpd_B = DiscreteCPD(node="B", values={"b": 0.0001, "-b": 0.9999})
    cpd_R = DiscreteCPD(
        node="R",
        parents=["E"],
        values={"e": {"r": 0.0002, "-r": 0.9998}, "-e": {"r": 0.9, "-r": 0.1}},
    )
    cpd_A = DiscreteCPD(
        node="A",
        parents=["E", "B"],
        values={
            ("-e", "-b"): {"a": 0.01, "-a": 0.99},
            ("e", "-b"): {"a": 0.2, "-a": 0.8},
            ("-e", "b"): {"a": 0.95, "-a": 0.05},
            ("e", "b"): {"a": 0.96, "-a": 0.04},
        },
    )
    cpd_W = DiscreteCPD(
        node="W",
        parents=["A"],
        values={"-a": {"w": 0.4, "-w": 0.6}, "a": {"w": 0.8, "-w": 0.2}},
    )
    cpd_G = DiscreteCPD(
        node="G",
        parents=["A"],
        values={"-a": {"g": 0.04, "-g": 0.96}, "a": {"g": 0.4, "-g": 0.6}},
    )

    G = DiscreteBayesianNetwork(
        states=g_states, cpds=[cpd_E, cpd_B, cpd_R, cpd_A, cpd_W, cpd_G]
    )
    return G


def tb2_bn() -> DiscreteBayesianNetwork:
    """A three-node network (A, B, C) with more than two states per node.

    The MAP solution is A=0, B=3, C=4.
    """
    cpd_A = DiscreteCPD(node="A", values=[0.436, 0.564])
    cpd_B = DiscreteCPD(
        node="B",
        parents=["A"],
        values={0: [0.128, 0.872], 1: [0.92, 0.08]},
    )
    cpd_C = DiscreteCPD(
        node="C",
        parents=["A", "B"],
        values={
            (0, 2): [0.21, 0.333, 0.457],
            (0, 3): [0.811, 0.0, 0.189],
            (1, 2): [0.2, 0.3, 0.5],
            (1, 3): [0.8, 0.0, 0.2],
        },
    )
    G = DiscreteBayesianNetwork(
        states={"A": [0, 1], "B": [2, 3], "C": [4, 5, 6]},
        cpds=[cpd_A, cpd_B, cpd_C],
    )
    return G


def wide_bn() -> DiscreteBayesianNetwork:
    """``WIDE_N`` binary nodes ``("A", 0)``, ..., ``("A", 9)``, all parents of B.

    B=1 is more likely the more of the A nodes are 1. The MAP solution is B=1
    with every A node 1 except ``("A", 0)``.
    """

    states: dict[Any, list[int]] = {("A", i): [0, 1] for i in range(WIDE_N)}
    states["B"] = [0, 1]

    cpds = []
    for i in range(WIDE_N):
        cpds.append(
            DiscreteCPD(node=("A", i), values=[1.0 / (i + 1), 1.0 - 1.0 / (i + 1)])
        )

    B_values = {}
    tmp = [[0, 1] for i in range(WIDE_N)]
    for index in itertools.product(*tmp):
        count = sum(i for i in index)
        B_values[index] = [1.0 - 1.0 * count / WIDE_N, 1.0 * count / WIDE_N]
    cpds.append(
        DiscreteCPD(
            node="B",
            parents=[("A", i) for i in range(WIDE_N)],
            values=B_values,
        )
    )

    G = DiscreteBayesianNetwork(states=states, cpds=cpds)

    solution_states: dict[Any, int] = {("A", i): 1 for i in range(WIDE_N)}
    solution_states["A", 0] = 0
    solution_states["B"] = 1
    return G


def wide_last_two_not_both_one_bn(family: str = "pyomo") -> ConstrainedGraphicalModel:
    """``wide_bn`` where ``("A", 8)`` and ``("A", 9)`` are not both 1.

    ``family`` is the constraint family: ``"pyomo"``, ``"smoek"``,
    ``"toulbar2"`` or ``"factor_oracle"``. The MAP solution is B=1 with every
    A node 1 except ``("A", 0)`` and ``("A", 8)``.
    """

    def pyomo() -> Any:
        @pyomo_constraint_fn()
        def constraints(model: Any) -> None:
            model.c = pyo.ConstraintList()
            model.c.add(model.V(("A", 8), 1) + model.V(("A", 9), 1) <= 1)

        return constraints

    def smoek() -> Any:
        @smoek_constraint_fn()
        def constraints(model: Any) -> Any:
            return model.V(("A", 8), 1) + model.V(("A", 9), 1) <= 1

        return constraints

    def toulbar2() -> Any:
        @toulbar2_constraint_fn()
        def constraints(M: Any) -> None:
            M.AddGeneralizedLinearConstraint(
                [M.V(("A", 8), 1), M.V(("A", 9), 1)], "<=", 1
            )

        return constraints

    def factor_oracle() -> Any:
        @oracle_constraint_fn(nodes=[("A", 8), ("A", 9)])
        def constraints(states: Any) -> bool:
            return states["A", 8] + states["A", 9] <= 1

        return constraints

    constraints = constraints_for(
        "wide_last_two_not_both_one_bn",
        family,
        {
            "pyomo": pyomo,
            "smoek": smoek,
            "toulbar2": toulbar2,
            "factor_oracle": factor_oracle,
        },
    )
    return ConstrainedGraphicalModel(wide_bn(), constraints=constraints)


def wide_no_adjacent_ones_bn(family: str = "pyomo") -> ConstrainedGraphicalModel:
    """``wide_bn`` where no two adjacent A nodes are both 1.

    ``family`` is the constraint family: ``"pyomo"``, ``"smoek"``,
    ``"toulbar2"`` or ``"factor_oracle"``. The MAP solution is B=0, with
    ``("A", i)`` 1 for i = 3, 5, 7, 9 and 0 for the others.
    """

    def pyomo() -> Any:
        @pyomo_constraint_fn()
        def constraints(model: Any) -> Any:
            model.I = pyo.RangeSet(0, WIDE_N - 1)  # noqa: E741

            def rule(model: Any, i: Any) -> Any:
                if i == 0:
                    return pyo.Constraint.Skip
                return model.V(("A", i - 1), 1) + model.V(("A", i), 1) <= 1

            model.c = pyo.Constraint(model.I, rule=rule)

        return constraints

    def smoek() -> Any:
        @smoek_constraint_fn()
        def constraints(M: Any) -> None:
            seq = smk.sequence(start=1, stop=WIDE_N - 1)
            i = smk.index()
            c = (
                smk.constraint()
                .expr(M.V(("A", i - 1), 1) + M.V(("A", i), 1) <= 1)
                .forall(i in seq)
            )
            M.add_components(I=seq, i=i, c=c)

        return constraints

    def toulbar2() -> Any:
        @toulbar2_constraint_fn()
        def constraints(M: Any) -> None:
            for i in range(1, WIDE_N):
                if i == 0:
                    continue
                M.AddGeneralizedLinearConstraint(
                    [M.V(("A", i - 1), 1), M.V(("A", i), 1)], "<=", 1
                )

        return constraints

    def factor_oracle() -> Any:
        @oracle_constraint_fn(nodes=[("A", t) for t in range(WIDE_N)])
        def constraints(states: Any) -> bool:
            for i in range(1, WIDE_N):
                if states["A", i - 1] + states["A", i] > 1:
                    return False
            return True

        return constraints

    constraints = constraints_for(
        "wide_no_adjacent_ones_bn",
        family,
        {
            "pyomo": pyomo,
            "smoek": smoek,
            "toulbar2": toulbar2,
            "factor_oracle": factor_oracle,
        },
    )
    return ConstrainedGraphicalModel(wide_bn(), constraints=constraints)

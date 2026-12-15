"""Example dynamic Bayesian networks.

The builders return networks, or constrained networks (named after the
constraint). Each constrained example is one builder whose ``family`` argument
chooses the constraint family the constraints are written in; an unknown family
raises :class:`~conin.exceptions.InvalidInputError`. The solutions in the
docstrings are for the stated ``stop``.
"""

from collections.abc import Iterator
from typing import Any

import pyomo.environ as pyo

from conin.constrained_models import ConstrainedGraphicalModel
from conin.constraints import (
    oracle_constraint_fn,
    pyomo_constraint_fn,
    smoek_constraint_fn,
    toulbar2_constraint_fn,
)
from conin.graphical_models import (
    DiscreteCPD,
    DynamicDiscreteBayesianNetwork,
    TimeIndex,
)


from ._families import constraints_for


def simple0_dbn() -> DynamicDiscreteBayesianNetwork:
    """One binary dynamic node Z.

    With ``stop=1`` the MAP solution is Z[0]=1, Z[1]=0.
    """
    t = TimeIndex()
    z_start_cpd = DiscreteCPD(node=("Z", 0), values=[0.5, 0.5])
    z_trans_cpd = DiscreteCPD(
        node=("Z", t),
        parents=[("Z", t - 1)],
        values={0: [0.7, 0.3], 1: [0.8, 0.2]},
    )

    G = DynamicDiscreteBayesianNetwork(
        dynamic_states={"Z": [0, 1]}, cpds=[z_start_cpd, z_trans_cpd], t=t
    )

    return G


def simple1_dbn() -> DynamicDiscreteBayesianNetwork:
    """Two binary dynamic nodes A and B, with A[t] a parent of B[t].

    With ``stop=1`` the MAP solution is A[0]=0, A[1]=1, B[0]=1, B[1]=0.
    """
    t = TimeIndex()

    cpd_start_A = DiscreteCPD(node=("A", 0), values=[0.9, 0.1])
    cpd_start_B = DiscreteCPD(
        node=("B", t),
        parents=[("A", t)],
        values={0: [0.2, 0.8], 1: [0.9, 0.1]},
    )
    cpd_trans_A = DiscreteCPD(
        node=("A", t),
        parents=[("A", t - 1)],
        values={0: [0.2, 0.8], 1: [0.9, 0.1]},
    )
    G = DynamicDiscreteBayesianNetwork(
        dynamic_states={"A": [0, 1], "B": [0, 1]},
        cpds=[cpd_start_A, cpd_start_B, cpd_trans_A],
        t=t,
    )

    return G


def simple1_steady_dbn(family: str = "pyomo") -> ConstrainedGraphicalModel:
    """``simple1_dbn`` where A and B keep their time-0 states at time 1.

    ``family`` is the constraint family: ``"pyomo"``, ``"smoek"``,
    ``"toulbar2"`` or ``"factor_oracle"``. With ``stop=1`` the MAP solution is
    A[0]=A[1]=0, B[0]=B[1]=1.
    """

    def pyomo() -> Any:
        @pyomo_constraint_fn()
        def constraints(model: Any) -> None:
            model.c = pyo.ConstraintList()
            model.c.add(model.V("A", 0, 0) == model.V("A", 1, 0))
            model.c.add(model.V("B", 0, 0) == model.V("B", 1, 0))

        return constraints

    def smoek() -> Any:
        @smoek_constraint_fn()
        def constraints(model: Any) -> Any:
            return [
                model.V("A", 0, 0) == model.V("A", 1, 0),
                model.V("B", 0, 0) == model.V("B", 1, 0),
            ]

        return constraints

    def factor_oracle() -> Any:
        def nodes(data: Any) -> Iterator[Any]:
            for t in data.T:
                yield ("A", t)
                yield ("B", t)

        @oracle_constraint_fn(nodes=nodes)
        def constraints(states: Any) -> bool:
            return states["A", 0] == states["A", 1] and states["B", 0] == states["B", 1]

        return constraints

    def toulbar2() -> Any:
        @toulbar2_constraint_fn()
        def constraints(M: Any) -> None:
            M.AddGeneralizedLinearConstraint(
                [M.V("A", 0, 0), M.V("A", 1, 0, coef=-1)], "==", 0
            )
            M.AddGeneralizedLinearConstraint(
                [M.V("B", 0, 0), M.V("B", 1, 0, coef=-1)], "==", 0
            )

        return constraints

    constraints = constraints_for(
        "simple1_steady_dbn",
        family,
        {
            "pyomo": pyomo,
            "smoek": smoek,
            "factor_oracle": factor_oracle,
            "toulbar2": toulbar2,
        },
    )
    return ConstrainedGraphicalModel(simple1_dbn(), constraints=constraints)


def weather_dbn() -> DynamicDiscreteBayesianNetwork:
    """A two-slice dynamic Bayesian network of the weather.

    The nodes are the weather W (Sunny, Cloudy, Rainy), the ground O (Dry,
    Wet), the temperature T (Hot, Mild, Cold) and the humidity H (Low, Medium,
    High). With ``stop=4`` the MAP solution is Sunny, Dry, Hot and Low at
    every time step.
    """
    W_states = ["Sunny", "Cloudy", "Rainy"]
    T_states = ["Hot", "Mild", "Cold"]
    O_states = ["Dry", "Wet"]
    H_states = ["Low", "Medium", "High"]

    t = TimeIndex()

    # Add intra-slice edges for both time slices

    # Add inter-slice edges

    # Define the parameters of the model. These CPDs are the same for every
    # later time slice.

    # Define CPDs
    # CPD for W (Weather transition)
    cpd_w_0 = DiscreteCPD(
        node=("W", 0),
        values={"Sunny": 0.6, "Cloudy": 0.3, "Rainy": 0.1},
    )

    cpd_w_1 = DiscreteCPD(
        node=("W", t),
        parents=[("W", t - 1)],
        values={
            "Sunny": {"Sunny": 0.7, "Cloudy": 0.2, "Rainy": 0.1},
            "Cloudy": {"Sunny": 0.3, "Cloudy": 0.4, "Rainy": 0.3},
            "Rainy": {"Sunny": 0.2, "Cloudy": 0.3, "Rainy": 0.5},
        },
    )

    # CPD for T (Temperature transition)
    cpd_t_0 = DiscreteCPD(
        node=("T", 0),
        values={"Hot": 0.5, "Mild": 0.4, "Cold": 0.1},
    )

    cpd_t_1 = DiscreteCPD(
        node=("T", t),
        parents=[("T", t - 1), ("W", t - 1)],
        values={
            ("Hot", "Sunny"): {"Hot": 0.8, "Mild": 0.2, "Cold": 0.0},
            ("Hot", "Cloudy"): {"Hot": 0.6, "Mild": 0.3, "Cold": 0.1},
            ("Hot", "Rainy"): {"Hot": 0.1, "Mild": 0.7, "Cold": 0.2},
            ("Mild", "Sunny"): {"Hot": 0.7, "Mild": 0.2, "Cold": 0.1},
            ("Mild", "Cloudy"): {"Hot": 0.4, "Mild": 0.5, "Cold": 0.1},
            ("Mild", "Rainy"): {"Hot": 0.2, "Mild": 0.3, "Cold": 0.5},
            ("Cold", "Sunny"): {"Hot": 0.6, "Mild": 0.3, "Cold": 0.1},
            ("Cold", "Cloudy"): {"Hot": 0.3, "Mild": 0.4, "Cold": 0.3},
            ("Cold", "Rainy"): {"Hot": 0.1, "Mild": 0.3, "Cold": 0.6},
        },
    )

    # CPD for O (Ground observation)
    cpd_o = DiscreteCPD(
        node=("O", t),
        parents=[("W", t)],
        values={
            "Sunny": {"Dry": 0.9, "Wet": 0.1},
            "Cloudy": {"Dry": 0.6, "Wet": 0.4},
            "Rainy": {"Dry": 0.2, "Wet": 0.8},
        },
    )

    # CPD for H (Humidity observation)
    cpd_h = DiscreteCPD(
        node=("H", t),
        parents=[("T", t), ("W", t)],
        values={
            ("Hot", "Sunny"): {"Low": 0.7, "Medium": 0.2, "High": 0.1},
            ("Hot", "Cloudy"): {"Low": 0.4, "Medium": 0.5, "High": 0.1},
            ("Hot", "Rainy"): {"Low": 0.1, "Medium": 0.3, "High": 0.6},
            ("Mild", "Sunny"): {"Low": 0.5, "Medium": 0.4, "High": 0.1},
            ("Mild", "Cloudy"): {"Low": 0.3, "Medium": 0.5, "High": 0.2},
            ("Mild", "Rainy"): {"Low": 0.2, "Medium": 0.3, "High": 0.5},
            ("Cold", "Sunny"): {"Low": 0.3, "Medium": 0.4, "High": 0.3},
            ("Cold", "Cloudy"): {"Low": 0.2, "Medium": 0.3, "High": 0.5},
            ("Cold", "Rainy"): {"Low": 0.1, "Medium": 0.2, "High": 0.7},
        },
    )

    dbn = DynamicDiscreteBayesianNetwork(
        dynamic_states={"W": W_states, "T": T_states, "O": O_states, "H": H_states},
        cpds=[cpd_w_0, cpd_w_1, cpd_t_0, cpd_t_1, cpd_o, cpd_h],
        t=t,
    )

    return dbn


def weather_two_rainy_dbn(family: str = "pyomo") -> ConstrainedGraphicalModel:
    """``weather_dbn`` with exactly two rainy days (W = "Rainy").

    ``family`` is the constraint family: ``"pyomo"``, ``"smoek"``,
    ``"toulbar2"`` or ``"factor_oracle"``. With ``stop=4`` the rainy days are 3
    and 4 in the MAP solution.
    """

    def pyomo() -> Any:
        @pyomo_constraint_fn()
        def constraints(model: Any, data: Any) -> None:
            model.c = pyo.Constraint(
                expr=sum(model.V("W", t, "Rainy") for t in data.T) == 2
            )

        return constraints

    def smoek() -> Any:
        @smoek_constraint_fn()
        def constraints(model: Any, data: Any) -> Any:
            return sum(model.V("W", t, "Rainy") for t in data.T) == 2

        return constraints

    def factor_oracle() -> Any:
        def nodes(data: Any) -> Iterator[Any]:
            for t in data.T:
                yield ("W", t)

        @oracle_constraint_fn(nodes=nodes)
        def constraints(states: Any, data: Any) -> bool:
            num = sum(states["W", t] == "Rainy" for t in data.T)
            if num == 2:
                return True
            return False

        return constraints

    def toulbar2() -> Any:
        @toulbar2_constraint_fn()
        def constraints(M: Any, data: Any) -> None:
            M.AddGeneralizedLinearConstraint(
                [M.V("W", t, "Rainy") for t in data.T], "==", 2
            )

        return constraints

    constraints = constraints_for(
        "weather_two_rainy_dbn",
        family,
        {
            "pyomo": pyomo,
            "smoek": smoek,
            "factor_oracle": factor_oracle,
            "toulbar2": toulbar2,
        },
    )
    return ConstrainedGraphicalModel(weather_dbn(), constraints=constraints)

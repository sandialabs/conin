"""Example Markov networks.

``abc_mn`` and ``abc_ranked_mn`` have three nodes A, B and C, each with states
0, 1 and 2, equal pairwise factors, and unary factors that decide the MAP
solution. The constrained examples add the constraint that A, B and C all
differ; their ``family`` argument chooses the constraint family the constraint
is written in, and an unknown family raises
:class:`~conin.exceptions.InvalidInputError`.
"""

from typing import Any

from conin.constrained_models import ConstrainedGraphicalModel
from conin.constraints import (
    oracle_constraint_fn,
    pyomo_constraint_fn,
    smoek_constraint_fn,
    toulbar2_constraint_fn,
)
from conin.graphical_models import DiscreteFactor, DiscreteMarkovNetwork

from ._families import constraints_for


def two_nodes_mn() -> DiscreteMarkovNetwork:
    """Two binary nodes A and B (Obbens, p.18).

    Non-uniform weights on the A_B factor remove a degeneracy w.r.t. the value
    of A. The MAP solution is A=0, B=1.
    """
    f1 = DiscreteFactor(["A"], {0: 1, 1: 1})
    f2 = DiscreteFactor(["B"], {0: 1, 1: 2})
    f3 = DiscreteFactor(["A", "B"], {(0, 0): 1, (0, 1): 3, (1, 0): 1, (1, 1): 1})
    return DiscreteMarkovNetwork(
        states={"A": [0, 1], "B": [0, 1]},
        edges=[("A", "B")],
        factors=[f1, f2, f3],
    )


def _abc(a: list[float], b: list[float], c: list[float]) -> DiscreteMarkovNetwork:
    """The ABC network with the given unary factor values."""
    factors = [
        DiscreteFactor(nodes=["A"], values=a),
        DiscreteFactor(nodes=["B"], values=b),
        DiscreteFactor(nodes=["C"], values=c),
        DiscreteFactor(nodes=["A", "B"], values=[1.0] * 9),
        DiscreteFactor(nodes=["B", "C"], values=[1.0] * 9),
        DiscreteFactor(nodes=["A", "C"], values=[1.0] * 9),
    ]
    return DiscreteMarkovNetwork(
        states={"A": [0, 1, 2], "B": [0, 1, 2], "C": [0, 1, 2]},
        edges=[("A", "B"), ("B", "C"), ("A", "C")],
        factors=factors,
    )


def abc_mn() -> DiscreteMarkovNetwork:
    """Three nodes with equal pairwise factors.

    The unary factors decide the MAP solution: A=2, B=2, C=1.
    """
    return _abc([1, 1, 2], [1, 1, 3], [1, 2, 1])


def abc_ranked_mn() -> DiscreteMarkovNetwork:
    """Like ``abc_mn``, with unary factors that rank the solutions.

    The best solution is A=2, B=2, C=1, the second best A=1, B=2, C=1.
    """
    return _abc([10, 19, 20], [10, 10, 30], [10, 20, 10])


def _all_different(family: str) -> Any:
    """The constraint that A, B and C all differ, in ``family``."""

    def pyomo() -> Any:
        @pyomo_constraint_fn()
        def all_different(model: Any) -> Any:
            @model.Constraint([0, 1, 2])
            def diff(M: Any, s: Any) -> Any:
                return M.V("A", s) + M.V("B", s) + M.V("C", s) <= 1

        return all_different

    def smoek() -> Any:
        @smoek_constraint_fn()
        def all_different(model: Any) -> Any:
            return [
                model.V("A", s) + model.V("B", s) + model.V("C", s) <= 1
                for s in [0, 1, 2]
            ]

        return all_different

    def toulbar2() -> Any:
        @toulbar2_constraint_fn()
        def all_different(M: Any) -> None:
            for i in [0, 1, 2]:
                M.AddGeneralizedLinearConstraint(
                    [M.V("A", i), M.V("B", i), M.V("C", i)], "<=", 1
                )

        return all_different

    def factor_oracle() -> Any:
        @oracle_constraint_fn(nodes=["A", "B", "C"])
        def all_different(states: Any) -> bool:
            return len(set(states.values())) == 3

        return all_different

    return constraints_for(
        "abc_all_different_mn",
        family,
        {
            "pyomo": pyomo,
            "smoek": smoek,
            "toulbar2": toulbar2,
            "factor_oracle": factor_oracle,
        },
    )


def abc_all_different_mn(family: str = "pyomo") -> ConstrainedGraphicalModel:
    """``abc_mn`` with the constraint that A, B and C all differ.

    ``family`` is the constraint family: ``"pyomo"``, ``"smoek"``,
    ``"toulbar2"`` or ``"factor_oracle"``. The MAP solution is A=0, B=2, C=1.
    """
    return ConstrainedGraphicalModel(abc_mn(), constraints=_all_different(family))


def abc_ranked_all_different_mn(family: str = "pyomo") -> ConstrainedGraphicalModel:
    """``abc_ranked_mn`` with the constraint that A, B and C all differ.

    ``family`` is the constraint family: ``"pyomo"``, ``"smoek"``,
    ``"toulbar2"`` or ``"factor_oracle"``. The best solution is A=0, B=2, C=1,
    the second best A=1, B=2, C=0.
    """
    return ConstrainedGraphicalModel(
        abc_ranked_mn(), constraints=_all_different(family)
    )

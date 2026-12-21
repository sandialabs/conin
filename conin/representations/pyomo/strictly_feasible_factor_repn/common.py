"""Strictly feasible Pyomo IP for the MN/BN/DBN/HMM ``"pyomo_strictly_feasible"`` representations.

* :class:`PyomoStrictlyFeasibleFactorRepresentation`: the base class of the
  MN/BN/DBN/HMM ``"pyomo_strictly_feasible"`` representations.
"""

from collections import defaultdict
from collections.abc import Iterable
from typing import Any

import munch
import pyomo.environ as pe
from pyomo.common.timing import TicTocTimer

from conin.constraints.base import Constraint
from conin.representations.base import Representation
from conin.representations.pyomo.constraints import apply_pyomo_constraints
from conin.representations.pyomo.factor_repn.common import add_c5_constraints
from conin.representations.pyomo.factor_repn.extract import (
    AssignmentDict,
    SDict,
    WDict,
    XDict,
)
from conin.util import State
from conin.util.constraint_data import merge_constraint_data
from conin.util.var_wrapper import PyomoVarWrapper


def _create_pyomo_map_query_model_strictly_feasible(
    *,
    S: SDict,
    X: XDict,
    assignment: AssignmentDict,
    w: WDict,
    var_index_map: dict[Any, Any] | None = None,
    variables: Any = None,
    timing: bool = False,
    omit_c5: bool = False,
) -> Any:
    #
    # S[i]: the (finite) set of possible values of variable Q_i
    #           Variable values v can be integers or strings
    #
    # X[f]: the (finite) set of possible configurations (rows) of factor f
    #           X[f] contains the configuration ids for factor f
    #
    # assignment[f,x,i]: the value of variable i in row x of factor f
    #           Note that assignment[f,x,i] \in S[i]
    #           Note that x \in X[f]
    #
    # w[f,x]: the log-probability of factor f in configuration x
    #           Note that x \in X[f]
    #
    # var_index_map[hr]: a dictionary that maps hashable value hr to variable name Q_i
    #
    # omit_c5: If True, the c5 constraints are not created.  Instead, the data
    #           needed to generate them is stored in model._c5_data, and the
    #           model.c5_cuts constraint list is used to store generated cuts.
    #
    if timing:  # pragma:nocover
        timer = TicTocTimer()
        timer.tic("create_MN_map_query_model_from_factorial - START")
    Q_indices = list(S.keys())  # a.k.a. Q
    IV = [(i, v) for i, values in S.items() for v in values]

    F = list(X.keys())
    FX = sorted((f, x) for f in X for x in X[f])

    # FIV[f, i, v]: the rows x of factor f in which variable i has value v
    FIV: defaultdict[tuple[Any, Any, Any], set[int]] = defaultdict(set)
    for f, x, i in assignment:
        FIV[f, i, assignment[f, x, i]].add(x)

    # The rows of probability 0 (they have no weight)
    zero_rows = [(f, x) for f, x in FX if (f, x) not in w]
    has_zero_factor_values = bool(zero_rows)

    # TODO: consistency checks on inputs
    #   assignment[f,x,i] in S[i]
    #   {(f,x) in w} == FX
    if timing:  # pragma:nocover
        timer.toc("DATA")

    #
    # Integer programming formulation
    #
    model = pe.ConcreteModel()
    # Every assignment is a solution of the IP without user constraints, so
    # an infeasible IP means that the constraints exclude every assignment.
    model.strictly_feasible = True

    # q[i,v] is 1 iff variable Q_i = v
    model.q = pe.Var(IV, within=pe.Binary)
    # r[f,x] is 1 iff factor f is in configuration (row) x
    model.r = pe.Var(FX, within=pe.Binary)
    if has_zero_factor_values:
        # infinite_loglikelihood is 1 iff a row of probability 0 is selected
        # (c3 and c4)
        model.infinite_loglikelihood = pe.Var(within=pe.Binary)

    if var_index_map is None:
        model.V = PyomoVarWrapper({iv: model.q[iv] for iv in IV})
    else:
        model.V = PyomoVarWrapper(
            {
                (i, v): model.q[index, v]
                for i, index in var_index_map.items()
                for v in S.get(index, [])
            }
        )

    if timing:  # pragma:nocover
        timer.toc("VARIABLES")

    # Each variable Q_i only assumes one value
    def c1_(M: Any, i: Any) -> Any:
        return sum(M.q[i, v] for v in S[i]) == 1

    model.c1 = pe.Constraint(Q_indices, rule=c1_)

    if timing:  # pragma:nocover
        timer.toc("c1")

    # Each factor f can only be in one configration for the joint distribution
    def c2_(M: Any, f: Any) -> Any:
        return sum(M.r[f, x] for x in X[f]) == 1

    model.c2 = pe.Constraint(F, rule=c2_)

    if timing:  # pragma:nocover
        timer.toc("c2")

    if has_zero_factor_values:

        def c3_(M: Any) -> Any:
            return M.infinite_loglikelihood <= sum(M.r[f, x] for f, x in zero_rows)

        model.c3 = pe.Constraint(rule=c3_)

        # At most one row per factor is selected (c2)
        def c4_(M: Any) -> Any:
            return len(F) * M.infinite_loglikelihood >= sum(
                M.r[f, x] for f, x in zero_rows
            )

        model.c4 = pe.Constraint(rule=c4_)

    if timing:  # pragma:nocover
        timer.toc("c3, c4")

    if omit_c5:
        # The c5 constraints are generated with cut generation when solving
        model._c5_data = munch.Munch(FIV=FIV)
        model.c5_cuts = pe.ConstraintList()
        model.has_omitted_c5 = True
    else:
        add_c5_constraints(model, FIV)
        model.has_omitted_c5 = False

    if timing:  # pragma:nocover
        timer.toc("c5")

    # The weight of a row of probability 0.  Each w[f, x] is at most 0, so an
    # assignment of positive probability scores at least min_score (the sum
    # of the factors' smallest weights), and one with a row of probability 0
    # at most zero_weight.  zero_weight is below min_score by |min_score| + 1,
    # a relative gap of more than 1/2, so a MIP gap tolerance (far smaller)
    # cannot accept an assignment of probability 0 when one of positive
    # probability exists.
    min_score = sum(min((w[f, x] for x in X[f] if (f, x) in w), default=0.0) for f in X)
    zero_weight = 2 * min_score - 1

    # Maximize the sum of log-values of all posible factors and configurations
    model.o = pe.Objective(
        expr=sum(w.get((f, x), zero_weight) * model.r[f, x] for f, x in FX),
        sense=pe.maximize,
    )

    if timing:  # pragma:nocover
        timer.toc("create_MN_map_query_model_from_factorial - STOP")

    return model


class PyomoStrictlyFeasibleFactorRepresentation(Representation):
    """The strictly feasible factor-repn integer program of a constrained MN/BN/DBN/HMM.

    Unlike :class:`~conin.representations.pyomo.factor_repn.common.PyomoFactorRepresentation`,
    the IP keeps the factor configurations with probability 0 (at a large
    penalty) instead of removing them, so it is feasible whenever the
    constraints and evidence are.

    The representation holds only evidence-independent data: the factor
    representation ``(S, X, assignment, w)`` of the (unrolled) Markov network, the
    variable-name map and the constraints.
    :meth:`create_model` builds a fresh Pyomo model on every call, fixes the
    evidence and then applies the constraints.

    Attributes
    ----------
    S, X, assignment, w : dict
        The factor representation (see
        :func:`_create_pyomo_map_query_model_strictly_feasible`).
    var_index_map : dict or None
        Node -> internal variable name, or ``None`` (nodes used as-is).
    pgm : GraphicalModel
        The model passed to the constraint applier (the MN, BN or unrolled BN/DBN).
    constraints : tuple
        The user constraints (families ``"pyomo"`` and ``"smoek"``).
    nodes : tuple
        The nodes of the (unrolled) model the IP ranges over.
    data : object or None
        The constrained model's application data.  The constraint functions
        see a copy of it with the fields of :meth:`constraint_data` set.

    Notes
    -----
    Nothing is mutated after construction, so one representation can serve
    several queries.  The factor dicts are shared with every model built from
    them, but the IP builder only reads them.
    """

    kind = "pyomo_strictly_feasible"

    def __init__(
        self,
        *,
        S: SDict,
        X: XDict,
        assignment: AssignmentDict,
        w: WDict,
        var_index_map: dict[Any, Any] | None,
        pgm: Any,
        constraints: Iterable[Constraint],
        nodes: Iterable[Any],
        data: Any = None,
    ) -> None:
        self.S = S
        self.X = X
        self.assignment = assignment
        self.w = w
        self.var_index_map = var_index_map
        self.pgm = pgm
        self.constraints = tuple(constraints)
        self.nodes = tuple(nodes)
        self.data = data

    def structure_fields(self) -> munch.Munch:
        """The constraint ``data`` fields of the structure params (none here).

        The DBN and HMM subclasses return ``start``, ``stop`` and ``T`` (or
        ``hmm``); see :mod:`conin.representations.unrolled`.
        """
        return munch.Munch()

    def constraint_data(
        self, *, evidence: Any = None, variables: Any = None
    ) -> munch.Munch:
        """The fields this representation adds to the constraint ``data`` for a query.

        ``variables`` and ``evidence`` plus :meth:`structure_fields`.  The
        constraint functions see these fields set on a copy of the
        constrained model's ``data`` (or just these fields if it has none).
        """
        fields = munch.Munch(variables=variables, evidence=evidence)
        fields.update(self.structure_fields())
        return fields

    def create_model(
        self,
        *,
        evidence: dict[Any, Any] | None = None,
        variables: Any = None,
        omit_c5: bool = False,
        timing: bool = False,
    ) -> Any:
        """Build a fresh strictly feasible Pyomo model for one query.

        Parameters
        ----------
        evidence : dict, optional
            ``{node: state}``; each ``model.V(node, state)`` is fixed to 1.
        variables : list, optional
            Passed to the constraint functions as ``data.variables``.
        omit_c5 : bool, optional
            Omit the c5 constraints (they are generated as cuts with gurobi).
        timing : bool, optional
            Print timing information.

        Returns
        -------
        pyomo.environ.ConcreteModel
        """
        model = _create_pyomo_map_query_model_strictly_feasible(
            S=self.S,
            X=self.X,
            assignment=self.assignment,
            w=self.w,
            var_index_map=self.var_index_map,
            variables=variables,
            timing=timing,
            omit_c5=omit_c5,
        )

        if evidence:
            for k, val in evidence.items():
                model.V(k, State(val)).fix(1)

        if self.constraints:
            apply_pyomo_constraints(
                pgm=self.pgm,
                constraints=self.constraints,
                model=model,
                data=merge_constraint_data(
                    self.data,
                    self.constraint_data(evidence=evidence, variables=variables),
                ),
            )

        return model

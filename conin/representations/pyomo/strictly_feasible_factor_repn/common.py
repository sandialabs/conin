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
from conin.representations.pyomo.factor_repn.extract import JDict, SDict, VDict, WDict
from conin.util import State
from conin.util.constraint_data import merge_constraint_data
from conin.util.var_wrapper import PyomoVarWrapper


def _create_pyomo_map_query_model_strictly_feasible(
    *,
    S: SDict,
    J: JDict,
    v: VDict,
    w: WDict,
    var_index_map: dict[Any, Any] | None = None,
    variables: Any = None,
    timing: bool = False,
    omit_c5: bool = False,
) -> Any:
    #
    # S[r]: the (finite) set of possible values of variable X_r
    #           Variable values s can be integers or strings
    #
    # J[i]: the (finite) set of possible configurations (rows) of factor i
    #           J[i] contains the configuration ids for factor i
    #
    # v[i,j,r]: the value of variable r in row j of factor i
    #           Note that v[i,j,r] \in S[r]
    #           Note that j \in J[i]
    #
    # w[i,j]: the log-probability of factor i in configuration j
    #           Note that j \in J[i]
    #
    # var_index_map[hr]: a dictionary that maps hashable value hr to variable name X_r
    #
    # omit_c5: If True, the c5 constraints are not created.  Instead, the data
    #           needed to generate them is stored in model._c5_data, and the
    #           model.c5_cuts constraint list is used to store generated cuts.
    #
    if timing:  # pragma:nocover
        timer = TicTocTimer()
        timer.tic("create_MN_map_query_model_from_factorial - START")
    R = list(S.keys())
    RS = [(r, s) for r, values in S.items() for s in values]

    J_keys = list(J.keys())
    IJ = sorted((i, j) for i in J for j in J[i])

    # IRS[i, r, s]: the rows j of factor i in which variable r has value s
    IRS: defaultdict[tuple[Any, Any, Any], set[int]] = defaultdict(set)
    for i, j, r in v:
        IRS[i, r, v[i, j, r]].add(j)

    # The rows of probability 0 (they have no weight)
    zero_rows = [(i, j) for i, j in IJ if (i, j) not in w]
    has_zero_factor_values = bool(zero_rows)

    # TODO: consistency checks on inputs
    #   v[i,j,r] in S[r]
    #   {(i,j) in w} == IJ
    if timing:  # pragma:nocover
        timer.toc("DATA")

    #
    # Integer programming formulation
    #
    model = pe.ConcreteModel()
    # Every assignment is a solution of the IP without user constraints, so
    # an infeasible IP means that the constraints exclude every assignment.
    model.strictly_feasible = True

    # x[r,s] is 1 iff variable X_r = s
    model.x = pe.Var(RS, within=pe.Binary)
    # y[i,j] is 1 iff factor i is in configuration (row) j
    model.y = pe.Var(IJ, within=pe.Binary)
    if has_zero_factor_values:
        # infinite_loglikelihood is 1 iff a row of probability 0 is selected
        # (c3 and c4)
        model.infinite_loglikelihood = pe.Var(within=pe.Binary)

    if var_index_map is None:
        model.V = PyomoVarWrapper({rs: model.x[rs] for rs in RS})
    else:
        model.V = PyomoVarWrapper(
            {
                (r, s): model.x[index, s]
                for r, index in var_index_map.items()
                for s in S.get(index, [])
            }
        )

    if timing:  # pragma:nocover
        timer.toc("VARIABLES")

    # Each variable X_r only assumes one value
    def c1_(M: Any, r: Any) -> Any:
        return sum(M.x[r, s] for s in S[r]) == 1

    model.c1 = pe.Constraint(R, rule=c1_)

    if timing:  # pragma:nocover
        timer.toc("c1")

    # Each factor i can only be in one configration for the joint distribution
    def c2_(M: Any, i: Any) -> Any:
        return sum(M.y[i, j] for j in J[i]) == 1

    model.c2 = pe.Constraint(J_keys, rule=c2_)

    if timing:  # pragma:nocover
        timer.toc("c2")

    if has_zero_factor_values:

        def c3_(M: Any) -> Any:
            return M.infinite_loglikelihood <= sum(M.y[i, j] for i, j in zero_rows)

        model.c3 = pe.Constraint(rule=c3_)

        # At most one row per factor is selected (c2)
        def c4_(M: Any) -> Any:
            return len(J_keys) * M.infinite_loglikelihood >= sum(
                M.y[i, j] for i, j in zero_rows
            )

        model.c4 = pe.Constraint(rule=c4_)

    if timing:  # pragma:nocover
        timer.toc("c3, c4")

    if omit_c5:
        # The c5 constraints are generated with cut generation when solving
        model._c5_data = munch.Munch(IRS=IRS)
        model.c5_cuts = pe.ConstraintList()
        model.has_omitted_c5 = True
    else:
        add_c5_constraints(model, IRS)
        model.has_omitted_c5 = False

    if timing:  # pragma:nocover
        timer.toc("c5")

    # The weight of a row of probability 0.  Each w[i, j] is at most 0, so an
    # assignment of positive probability scores at least min_score (the sum
    # of the factors' smallest weights), and one with a row of probability 0
    # at most zero_weight.  zero_weight is below min_score by |min_score| + 1,
    # a relative gap of more than 1/2, so a MIP gap tolerance (far smaller)
    # cannot accept an assignment of probability 0 when one of positive
    # probability exists.
    min_score = sum(min((w[i, j] for j in J[i] if (i, j) in w), default=0.0) for i in J)
    zero_weight = 2 * min_score - 1

    # Maximize the sum of log-values of all posible factors and configurations
    model.o = pe.Objective(
        expr=sum(w.get((i, j), zero_weight) * model.y[i, j] for i, j in IJ),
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
    representation ``(S, J, v, w)`` of the (unrolled) Markov network, the
    variable-name map and the constraints.
    :meth:`create_model` builds a fresh Pyomo model on every call, fixes the
    evidence and then applies the constraints.

    Attributes
    ----------
    S, J, v, w : dict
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
        J: JDict,
        v: VDict,
        w: WDict,
        var_index_map: dict[Any, Any] | None,
        pgm: Any,
        constraints: Iterable[Constraint],
        nodes: Iterable[Any],
        data: Any = None,
    ) -> None:
        self.S = S
        self.J = J
        self.v = v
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
            J=self.J,
            v=self.v,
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

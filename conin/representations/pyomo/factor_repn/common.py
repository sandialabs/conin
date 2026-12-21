"""Shared Pyomo helpers for the ``"pyomo"`` and ``"pyomo_network_flow"`` representations.

* :class:`PyomoFactorRepresentation`: the base class of the MN/BN/DBN/HMM
  ``"pyomo"`` representations.
"""

from collections import defaultdict
from collections.abc import Generator, Iterable, Mapping
from typing import Any

import munch
import pyomo.environ as pe
from pyomo.common.timing import TicTocTimer

from conin.constraints.base import Constraint
from conin.representations.base import Representation
from conin.representations.pyomo.factor_repn.extract import (
    AssignmentDict,
    SDict,
    WDict,
    XDict,
)
from conin.representations.pyomo.constraints import apply_pyomo_constraints
from conin.util import try_import, State
from conin.util.constraint_data import merge_constraint_data
from conin.util.var_wrapper import PyomoVarWrapper

with try_import() as gurobipy_available:
    import gurobipy


"""
Notes on this integer program:

The equations for Example 6 in Obbens appear to have an error.
Specifically, the constants associate with c4 are missing.

The likelihood model needs to reference calX_c not X_c

Need to define calX_r and calX_i

Why use k_i?  Use r instead.
"""

"""
Notes on the size of this integer program:

Suppose we have N variables with at most k values, and M factors with at
most l variables in each configuration.  I agree that the maximum number
of variables is Nk + Mk^l.  But it might be more intuitive to characterize
the number of variables w.r.t. the maximum number of configurations, c.
This would give a maximum number of variables as Nk + Mc.  Clearly, c <=
k^l, but in practice models may be more sparse and thus the original
complexity analysis would be too pessimistic.

Similarly, the number of constraints in c4 is O(Mc), so the total number
of constraints is O(N + M + Mcl + Mc) = O(N + Mcl).
"""


def add_c5_constraints(model: Any, FIV: Mapping[tuple[Any, Any, Any], set[int]]) -> Any:
    """Add the full set of c5 constraints to a model that was created with
    ``use_cut_generation=True``.  This is a no-op for models that already include c5.
    """

    def c5_(M: Any, f: Any, i: Any, v: Any) -> Any:
        return sum(M.r[f, x] for x in FIV[f, i, v]) == M.q[i, v]

    model.c5 = pe.Constraint(sorted(FIV.keys()), rule=c5_)
    return model


class C5LazyCutGenerator:
    """
    Gurobi callback that generates the c5 constraints on demand for models
    created with ``use_cut_generation=True``.

    Without c5, the factor configuration variables (r) are decoupled from
    the variable-value indicators (q).  This callback separates violated c5
    rows:

    * MIPSOL: every violated c5 row for the candidate integer solution is
      added as a lazy constraint.  This is required for correctness.  Only
      the violated side of each c5 equality is added.
    * MIPNODE (optional, ``user_cuts=True``): the most violated c5 rows for
      the node LP relaxation are added as user cuts to tighten the bound.

    Each cut is an exact c5 row, so the optimal solution is identical to the
    solution of the full model.
    """

    def __init__(
        self,
        model: Any,
        *,
        user_cuts: bool = False,
        tol: float = 1e-6,
        max_cuts_per_node: int = 100,
    ) -> None:
        self.model = model
        self.FIV = model._c5_data.FIV
        self.user_cuts = user_cuts
        self.tol = tol
        self.max_cuts_per_node = max_cuts_per_node
        self.variables = list(model.q.values()) + list(model.r.values())
        # Map from (f,i,v,sense) to the Pyomo constraint created for it
        self.cuts: dict[tuple[Any, ...], Any] = {}
        self.num_lazy_cuts = 0
        self.num_user_cuts = 0

    def _get_rows(self) -> Generator[tuple[Any, list[Any], Any], None, None]:
        # WEH - Should we cache this?  This could be big.
        model = self.model
        for key in sorted(self.FIV.keys()):
            yield (
                key,
                [model.r[key[0], x] for x in self.FIV[key]],
                model.q[key[1], key[2]],
            )

    def _violated_rows(
        self, tol: float, skip_added: bool = False
    ) -> Generator[tuple[float, tuple[Any, ...]], None, None]:
        """
        Returns a list of tuples (violation, cut_key), where cut_key is
        (f, i, v, sense).  If sense is 1, then sum r[f,x] > q[i,v] and the
        cut is sum r[f,x] <= q[i,v].  Otherwise, sense is -1 and the cut is
        sum r[f,x] >= q[i,v].
        """
        for key, rvars, qvar in self._get_rows():
            diff = sum(var.value for var in rvars) - qvar.value
            if diff > tol:
                cut_key = key + (1,)
            elif diff < -tol:
                cut_key = key + (-1,)
            else:
                continue
            if skip_added and cut_key in self.cuts:
                continue
            yield (abs(diff), cut_key)

    def _get_cut(self, cut_key: tuple[Any, ...]) -> Any:
        # N.B. The gurobi_persistent cbLazy() and cbCut() methods do not
        # support equality constraints, so each side of c5 is added separately.
        con = self.cuts.get(cut_key, None)
        if con is None:
            f, i, v, sense = cut_key
            lhs = sum(self.model.r[f, x] for x in self.FIV[f, i, v])
            rhs = self.model.q[i, v]
            if sense > 0:
                con = self.model.c5_cuts.add(lhs <= rhs)
            else:
                con = self.model.c5_cuts.add(lhs >= rhs)
            self.cuts[cut_key] = con
        return con

    def __call__(self, cb_m: Any, cb_opt: Any, cb_where: Any) -> None:
        GRB = gurobipy.GRB
        if cb_where == GRB.Callback.MIPSOL:
            cb_opt.cbGetSolution(vars=self.variables)
            for _, cut_key in self._violated_rows(0.5):
                cb_opt.cbLazy(self._get_cut(cut_key))
                self.num_lazy_cuts += 1

        elif self.user_cuts and cb_where == GRB.Callback.MIPNODE:
            if cb_opt.cbGet(GRB.Callback.MIPNODE_STATUS) != GRB.OPTIMAL:
                return
            cb_opt.cbGetNodeRel(vars=self.variables)
            violated = list(self._violated_rows(self.tol, skip_added=True))
            violated.sort(key=lambda t: -t[0])
            for _, cut_key in violated[: self.max_cuts_per_node]:
                cb_opt.cbCut(self._get_cut(cut_key))
                self.num_user_cuts += 1


def _create_pyomo_map_query_model(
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
    # S[i]: the (finite) set of possible values of variable X_i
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
    # var_index_map[hr]: a dictionary that maps hashable value hr to variable name X_i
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
    FX = sorted(w.keys())
    FX_set = set(w.keys())

    # FIV[f, i, v]: the rows x of factor f in which variable i has value v
    FIV: defaultdict[tuple[Any, Any, Any], set[int]] = defaultdict(set)
    for f, x, i in assignment:
        if (f, x) in FX_set:
            FIV[f, i, assignment[f, x, i]].add(x)

    # TODO: consistency checks on inputs
    #   assignment[f,x,i] in S[i]
    #   {(f,x) in w} == FX
    if timing:  # pragma:nocover
        timer.toc("DATA")

    #
    # Integer programming formulation
    #
    model = pe.ConcreteModel()
    # The rows of probability 0 are left out, so an infeasible IP may mean
    # that the remaining assignments have probability 0.
    model.strictly_feasible = False

    # q[i,v] is 1 iff variable X_i = v
    model.q = pe.Var(IV, within=pe.Binary)
    # r[f,x] is 1 iff factor f is in configuration (row) x
    model.r = pe.Var(FX, within=pe.Binary)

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

    # Each variable X_i only assumes one value
    def c1_(M: Any, i: Any) -> Any:
        return sum(M.q[i, v] for v in S[i]) == 1

    model.c1 = pe.Constraint(Q_indices, rule=c1_)

    if timing:  # pragma:nocover
        timer.toc("c1")

    # Each factor f can only be in one configration for the joint distribution
    def c2_(M: Any, f: Any) -> Any:
        rows = [x for x in X[f] if (f, x) in FX_set]
        if not rows:
            # Every row of factor f has probability 0, so no assignment is left
            return pe.Constraint.Infeasible
        return sum(M.r[f, x] for x in rows) == 1

    model.c2 = pe.Constraint(F, rule=c2_)

    if timing:  # pragma:nocover
        timer.toc("c2")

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

    # Maximize the sum of log-values of all posible factors and configurations
    model.o = pe.Objective(
        expr=sum(w[f, x] * model.r[f, x] for f, x in FX), sense=pe.maximize
    )

    if timing:  # pragma:nocover
        timer.toc("create_MN_map_query_model_from_factorial - STOP")

    return model


class PyomoFactorRepresentation(Representation):
    """The factor-repn integer program of a constrained MN/BN/DBN/HMM.

    The representation holds only evidence-independent data: the factor
    representation ``(S, X, assignment, w)`` of the (unrolled) Markov network, the
    variable-name map and the constraints.
    :meth:`create_model` builds a fresh Pyomo model on every call, fixes the
    evidence and then applies the constraints.

    Attributes
    ----------
    S, X, assignment, w : dict
        The factor representation (see
        :func:`_create_pyomo_map_query_model`).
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

    kind = "pyomo"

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
        """Build a fresh Pyomo model for one query.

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
        model = _create_pyomo_map_query_model(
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

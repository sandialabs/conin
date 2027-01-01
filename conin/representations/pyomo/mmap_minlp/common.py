r"""Shared Pyomo helpers for the ``"pyomo_mmap_minlp"`` representations.

* :class:`PyomoMMAPMINLPRepresentation`: the base class of the MN/BN/DBN/HMM
  ``"pyomo_mmap_minlp"`` representations.

The MINLP maximizes ``P(q) = sum_s p(q, s, e)`` over the states ``q`` of the
query variables, where the sum is over the *scenarios* ``s^1, ..., s^K``: the
configurations of the nuisance variables (neither query nor evidence)::

    max   sum_k y[k]
    s.t.  rho[k] == sum_{f,x} w^k[f,x] * r[f,x] + beta[k]             (c_rho)
          L[k] <= rho[k] <= U[k]                                      (bounds)
          y[k] <= exp(rho[k] - W)                                     (c_exp)
          y[k] <= exp(U[k] - W) * z[k]                                (c_yz)
          A_q q <= b[k] + M[k] * (1 - z[k])                           (c_bigm)
          sum_v q[i,v] == 1                                           (c1)
          sum_x r[f,x] == 1                                           (c2)
          q[i,v] == sum_{x: x_i = v} r[f,x]                           (c5)
          q, r, z binary

Here ``x`` ranges over the configurations of the *query part* of factor ``f``,
and ``z[k]`` can be 1 only if scenario ``k`` is feasible for ``q``.

This assumes that every log-weight is finite.  Rows of probability zero have
none, and they are handled as follows, so no term is built for them:

* a scenario that has probability zero for every ``q`` is omitted;
* ``r[f,x]`` is omitted if ``x`` has probability zero in every scenario;
* otherwise, if ``x`` has probability zero in scenario ``k``, then
  ``w^k[f,x] * r[f,x]`` is left out of ``rho[k]``, and ``z[k]`` (so ``y[k]``)
  is 0 when ``r[f,x]`` is 1::

    z[k] <= sum_{x: w^k[f,x] finite} r[f,x]                           (c_zero)

Finally, ``sum_k z[k] >= 1`` (c_feasible) excludes the ``q`` without a feasible
scenario of nonzero probability, so the MINLP is infeasible if there is no
other ``q``.
"""

import itertools
import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import munch
import numpy as np
import pyomo.environ as pe
from pyomo.common.collections import ComponentMap
from pyomo.gdp import Disjunction
from pyomo.repn.standard_repn import generate_standard_repn

from conin.constraints.base import Constraint
from conin.exceptions import InfeasibleQueryError, InvalidInputError
from conin.representations.base import Representation
from conin.representations.pyomo.constraints import apply_pyomo_constraints
from conin.representations.pyomo.factor_repn.extract import (
    AssignmentDict,
    SDict,
    WDict,
    XDict,
)
from conin.util import State
from conin.util.constraint_data import merge_constraint_data
from conin.util.var_wrapper import PyomoVarWrapper

# Tolerance for deciding that a linear constraint always or never holds.
_TOL = 1e-9


@dataclass(frozen=True)
class LinearRow:
    """The constraint ``sum(coefs[i, v] * q[i, v]) <= ub`` over all the nodes."""

    name: str
    coefs: dict[tuple[Any, State], float]
    ub: float


@dataclass(frozen=True)
class _QueryRow:
    """A :class:`LinearRow` for fixed nuisance and evidence values.

    It is ``sum(coefs[i, v] * q[i, v]) <= b[k]`` in scenario ``k``.  ``lo`` and
    ``hi`` are the least and greatest left-hand side over all ``q``.
    ``same`` is True if the row has no nuisance variables, so that ``b[k]``
    does not depend on ``k``.
    """

    name: str
    coefs: dict[tuple[Any, State], float]
    b: np.ndarray
    lo: float
    hi: float
    same: bool

    def never(self) -> np.ndarray:
        """Whether no ``q`` satisfies the row, for every scenario."""
        return self.lo > self.b + _TOL * np.maximum(1, np.abs(self.b))

    def always(self) -> np.ndarray:
        """Whether every ``q`` satisfies the row, for every scenario."""
        return self.hi <= self.b + _TOL * np.maximum(1, np.abs(self.b))


@dataclass(frozen=True)
class _QueryFactor:
    """A factor with query variables, in every scenario.

    ``nodes`` are its query variables, ``configs`` their configurations, and
    ``w[k, x]`` is the log-weight of ``configs[x]`` in scenario ``k`` (``-inf``
    for probability zero).
    """

    nodes: list[Any]
    configs: list[tuple[State, ...]]
    w: np.ndarray


def linear_rows(
    model: Any, q: Mapping[tuple[Any, State], Any], own: Iterable[Any] = ()
) -> list[LinearRow]:
    """The constraints on ``model`` as linear rows over the indicators ``q``.

    A variable of ``q`` that is fixed (and not in ``own``, the ones fixed by
    CONIN) gives the rows ``q[i,v] == value``.  The variables of ``q`` are
    unfixed.

    Raises
    ------
    NotImplementedError
        If a constraint is not linear or uses variables other than ``q``
        (such as the indicator variables of a disjunction), or if the model
        has other components that restrict the solutions.
    """
    for ctype in (pe.Objective, pe.SOSConstraint, pe.LogicalConstraint, Disjunction):
        for comp in model.component_objects(ctype, active=True):
            raise NotImplementedError(
                f"The marginal MAP MINLP supports linear constraints only, but a "
                f"constraint added the {ctype.__name__} {comp.name!r}"
            )

    rows: list[LinearRow] = []

    def add(name: str, coefs: dict[Any, float], lb: Any, ub: Any) -> None:
        if ub is not None:
            rows.append(LinearRow(name, coefs, float(ub)))
        if lb is not None:
            rows.append(
                LinearRow(name, {iv: -a for iv, a in coefs.items()}, -float(lb))
            )

    own = set(own)
    key_of = ComponentMap()
    for iv, var in q.items():
        key_of[var] = iv
        if var.fixed:
            # CONIN fixed its own to 1; another value contradicts the evidence.
            if iv not in own or var.value != 1:
                add(f"fix {var.name}", {iv: 1.0}, var.value, var.value)
            var.unfix()

    for con in model.component_data_objects(pe.Constraint, active=True):
        repn = generate_standard_repn(con.body, quadratic=False)
        if not repn.is_linear():
            raise NotImplementedError(
                f"The marginal MAP MINLP supports linear constraints only, but "
                f"{con.name!r} is nonlinear"
            )
        coefs: dict[Any, float] = {}
        for var, coef in zip(repn.linear_vars, repn.linear_coefs):
            if var not in key_of:
                raise NotImplementedError(
                    "The marginal MAP MINLP supports constraints on the variables "
                    f"model.V(...) only, but {con.name!r} uses {var.name!r}"
                )
            coefs[key_of[var]] = float(coef)
        constant = pe.value(repn.constant)
        lb, ub = pe.value(con.lower), pe.value(con.upper)
        add(
            con.name,
            coefs,
            None if lb is None else lb - constant,
            None if ub is None else ub - constant,
        )
    return rows


def _query_factors(
    *,
    X: XDict,
    assignment: AssignmentDict,
    w: WDict,
    query: Sequence[Any],
    evidence: Mapping[Any, State],
    nuisance: Sequence[Any],
    scenarios: Sequence[tuple[State, ...]],
) -> tuple[dict[str, _QueryFactor], np.ndarray]:
    """The factors with query variables, and ``beta[k]`` (the other factors)."""
    query_set = set(query)
    position = {i: n for n, i in enumerate(nuisance)}
    nodes_of: dict[str, list[Any]] = {f: [] for f in X}
    for f, x, i in assignment:
        if x == X[f][0]:
            nodes_of[f].append(i)

    factors: dict[str, _QueryFactor] = {}
    beta = np.zeros(len(scenarios))
    for f, nodes in nodes_of.items():
        f_query = [i for i in nodes if i in query_set]
        f_nuisance = [i for i in nodes if i in position]
        f_evidence = [i for i in nodes if i in evidence]

        # table[s_f][x]: the finite log-weights that agree with the evidence
        table: dict[tuple[State, ...], dict[int, float]] = {}
        config_id: dict[tuple[State, ...], int] = {}
        for x in X[f]:
            if (f, x) not in w:
                continue
            if any(assignment[f, x, i] != evidence[i] for i in f_evidence):
                continue
            config = tuple(assignment[f, x, i] for i in f_query)
            s_f = tuple(assignment[f, x, i] for i in f_nuisance)
            j = config_id.setdefault(config, len(config_id))
            table.setdefault(s_f, {})[j] = w[f, x]

        # Without query variables there is one (empty) configuration.
        values = np.full((len(scenarios), max(len(config_id), 1)), -np.inf)
        positions = [position[i] for i in f_nuisance]
        for k, s in enumerate(scenarios):
            for j, value in table.get(tuple(s[n] for n in positions), {}).items():
                values[k, j] = value
        if f_query:
            factors[f] = _QueryFactor(f_query, list(config_id), values)
        else:
            beta += values[:, 0]
    return factors, beta


def _query_rows(
    *,
    rows: Iterable[LinearRow],
    S: SDict,
    query: Sequence[Any],
    evidence: Mapping[Any, State],
    nuisance: Sequence[Any],
    scenarios: Sequence[tuple[State, ...]],
) -> list[_QueryRow]:
    """Move the nuisance and evidence terms of ``rows`` to the right-hand side."""
    query_set = set(query)
    position = {i: n for n, i in enumerate(nuisance)}
    result = []
    for row in rows:
        coefs = {iv: a for iv, a in row.coefs.items() if iv[0] in query_set}
        fixed = sum(a for (i, v), a in row.coefs.items() if evidence.get(i) == v)
        terms = [
            (position[i], v, a) for (i, v), a in row.coefs.items() if i in position
        ]
        b = np.array(
            [
                row.ub - fixed - sum(a for n, v, a in terms if s[n] == v)
                for s in scenarios
            ]
        )
        nodes = dict.fromkeys(i for i, _ in coefs)
        by_node = [[coefs.get((i, v), 0.0) for v in S[i]] for i in nodes]
        result.append(
            _QueryRow(
                name=row.name,
                coefs=coefs,
                b=b,
                lo=sum(min(a) for a in by_node),
                hi=sum(max(a) for a in by_node),
                same=not terms,
            )
        )
    return result


def _scenario_log_values(
    q: Mapping[Any, State],
    factors: Iterable[_QueryFactor],
    beta: np.ndarray,
    rows: Iterable[_QueryRow],
) -> np.ndarray:
    """The log-likelihood of each scenario with ``q`` (``-inf`` if it is infeasible)."""
    rho = beta.copy()
    for factor in factors:
        config = tuple(q[i] for i in factor.nodes)
        if config not in factor.configs:
            return np.full(len(beta), -np.inf)
        rho += factor.w[:, factor.configs.index(config)]
    for row in rows:
        lhs = sum(a for (i, v), a in row.coefs.items() if q[i] == v)
        rho[lhs > row.b + _TOL * np.maximum(1, np.abs(row.b))] = -np.inf
    return rho


def _log_value(
    q: Mapping[Any, State],
    factors: Iterable[_QueryFactor],
    beta: np.ndarray,
    rows: Iterable[_QueryRow],
) -> float:
    """``log P(q)``, or ``-inf`` if no scenario is feasible and nonzero for ``q``."""
    return float(np.logaddexp.reduce(_scenario_log_values(q, factors, beta, rows)))


@dataclass(frozen=True)
class MMAPData:
    """The scenarios of a marginal MAP MINLP (``model._mmap_data``).

    ``query`` and ``nuisance`` are the internal names of the query and nuisance
    variables (``node_of`` maps them to the nodes), and ``scenarios[k]`` the
    states of the nuisance variables in scenario ``k``.  ``L[k]`` and ``U[k]``
    bound its log-likelihood when ``z[k]`` is 1.
    """

    query: list[Any]
    nuisance: list[Any]
    node_of: dict[Any, Any]
    scenarios: list[tuple[State, ...]]
    L: list[float]
    U: list[float]
    factors: list[_QueryFactor]
    beta: np.ndarray
    rows: list[_QueryRow]

    def scenario_states(self, k: int) -> dict[Any, Any]:
        """``{node: state}`` for the nuisance variables in scenario ``k``."""
        return {
            self.node_of[i]: v.value for i, v in zip(self.nuisance, self.scenarios[k])
        }

    def scenario_log_values(self, states: Mapping[Any, Any]) -> np.ndarray:
        """The log-likelihood of each scenario for the query ``states`` (``{node: state}``).

        It is ``-inf`` for the scenarios that are infeasible or have probability
        zero.  Unlike ``model.rho``, it is exact, and needs no solution.
        """
        q = {i: State(states[self.node_of[i]]) for i in self.query}
        return _scenario_log_values(q, self.factors, self.beta, self.rows)


def _greedy_shift(
    S: SDict,
    query: Sequence[Any],
    factors: Sequence[_QueryFactor],
    beta: np.ndarray,
    rows: Sequence[_QueryRow],
) -> float:
    """``log P(q)`` of the ``q`` found by greedy single-variable changes.

    The search starts with every query variable in its first state.  The
    result is ``-inf`` if it finds no ``q`` with ``P(q) > 0``.
    """
    q = {i: S[i][0] for i in query}
    best = _log_value(q, factors, beta, rows)
    while True:
        moves = [{**q, i: v} for i in query for v in S[i] if v != q[i]]
        values = [_log_value(move, factors, beta, rows) for move in moves]
        if not values or max(values) <= best:
            return best
        best = max(values)
        q = moves[values.index(best)]


def _create_pyomo_mmap_minlp_model(
    *,
    S: SDict,
    X: XDict,
    assignment: AssignmentDict,
    w: WDict,
    query: Sequence[Any],
    evidence: Mapping[Any, State],
    rows: Iterable[LinearRow] = (),
    var_index_map: Mapping[Any, Any] | None = None,
    W: float | None = None,
) -> Any:
    #
    # S, X, assignment, w: the factor representation (see
    #           factor_repn.extract.extract_factor_representation_)
    #
    # query: the query variables Q_i (keys of S)
    #
    # evidence[i]: the state of evidence variable i.  The variables that are
    #           neither query nor evidence are the nuisance variables.
    #
    # rows: linear constraints on the indicators of all the variables
    #
    # var_index_map[hr]: a dictionary that maps hashable value hr to variable name Q_i
    #
    # W: the shift of the scenario log-likelihoods
    #
    nuisance = [i for i in S if i not in set(query) and i not in evidence]
    scenarios = list(itertools.product(*(S[i] for i in nuisance)))

    factors, beta = _query_factors(
        X=X,
        assignment=assignment,
        w=w,
        query=query,
        evidence=evidence,
        nuisance=nuisance,
        scenarios=scenarios,
    )
    q_rows = _query_rows(
        rows=rows,
        S=S,
        query=query,
        evidence=evidence,
        nuisance=nuisance,
        scenarios=scenarios,
    )

    # Omit the scenarios that are infeasible or have probability 0 for every q
    keep = np.isfinite(beta)
    for factor in factors.values():
        keep &= np.isfinite(factor.w).any(axis=1)
    for row in q_rows:
        keep &= ~row.never()
    if not keep.any():
        raise InfeasibleQueryError(
            "Every assignment is infeasible or has probability zero: the evidence "
            "or the constraints exclude all"
        )
    scenarios = [s for s, kept in zip(scenarios, keep) if kept]
    beta = beta[keep]
    factors = {
        f: _QueryFactor(factor.nodes, factor.configs, factor.w[keep])
        for f, factor in factors.items()
    }
    q_rows = [
        _QueryRow(row.name, row.coefs, row.b[keep], row.lo, row.hi, row.same)
        for row in q_rows
    ]
    K = range(len(scenarios))

    # finite[f][k, x]: whether configuration x of factor f has a log-weight in
    # scenario k
    finite = {f: np.isfinite(factor.w) for f, factor in factors.items()}
    FX = [
        (f, x) for f in factors for x in np.flatnonzero(finite[f].any(axis=0)).tolist()
    ]
    rows_of: dict[str, list[int]] = {f: [] for f in factors}
    for f, x in FX:
        rows_of[f].append(x)

    # L[k], U[k]: bounds on the log-likelihood of a scenario with z[k] = 1
    L, U = beta.copy(), beta.copy()
    # A term that is left out of rho[k] counts as 0, so when z[k] = 0 rho[k]
    # may be outside of L[k]..U[k].
    rho_lb, rho_ub = beta.copy(), beta.copy()
    for f, factor in factors.items():
        lo = np.where(finite[f], factor.w, np.inf).min(axis=1)
        hi = np.where(finite[f], factor.w, -np.inf).max(axis=1)
        partial = ~finite[f][:, rows_of[f]].all(axis=1)
        L += lo
        U += hi
        rho_lb += np.where(partial, np.minimum(lo, 0), lo)
        rho_ub += np.where(partial, np.maximum(hi, 0), hi)

    if W is None:
        W = _greedy_shift(S, query, list(factors.values()), beta, q_rows)
        if W == -math.inf:
            W = float(np.max((U + L) / 2))

    #
    # Mixed-integer nonlinear programming formulation
    #
    model = pe.ConcreteModel()
    # The rows of probability 0 are left out, so an infeasible MINLP may mean
    # that the remaining assignments have probability 0.
    model.strictly_feasible = False
    model.has_omitted_c5 = False

    names = {i: i for i in S} if var_index_map is None else var_index_map
    model._mmap_data = MMAPData(
        query=list(query),
        nuisance=nuisance,
        node_of={i: node for node, i in names.items()},
        scenarios=scenarios,
        L=L.tolist(),
        U=U.tolist(),
        factors=list(factors.values()),
        beta=beta,
        rows=q_rows,
    )

    # The log of the marginal of the solution is W + log(value(model.o))
    model.W = pe.Param(initialize=W, within=pe.Reals)

    # q[i,v] is 1 iff query variable Q_i = v
    model.q = pe.Var([(i, v) for i in query for v in S[i]], within=pe.Binary)
    # r[f,x] is 1 iff the query part of factor f is in configuration x
    model.r = pe.Var(FX, within=pe.Binary)
    # z[k] is 1 only if scenario k is feasible and has nonzero probability
    model.z = pe.Var(K, within=pe.Binary)
    # rho[k]: the log-likelihood of scenario k
    model.rho = pe.Var(K, bounds=lambda M, k: (float(rho_lb[k]), float(rho_ub[k])))
    # y[k]: the scaled likelihood of scenario k
    y_ub = [math.exp(U[k] - W) for k in K]
    model.y = pe.Var(K, bounds=lambda M, k: (0, y_ub[k]))

    query_set = set(query)
    model.V = PyomoVarWrapper(
        {
            (node, v): model.q[i, v]
            for node, i in names.items()
            if i in query_set
            for v in S[i]
        }
    )

    # Each query variable Q_i only assumes one value
    def c1_(M: Any, i: Any) -> Any:
        return sum(M.q[i, v] for v in S[i]) == 1

    model.c1 = pe.Constraint(query, rule=c1_)

    # Each factor f can only be in one configuration
    def c2_(M: Any, f: Any) -> Any:
        return sum(M.r[f, x] for x in rows_of[f]) == 1

    model.c2 = pe.Constraint(list(factors), rule=c2_)

    # The configuration of factor f agrees with the query variables
    def c5_(M: Any, f: Any, i: Any, v: Any) -> Any:
        factor = factors[f]
        n = factor.nodes.index(i)
        return M.q[i, v] == sum(
            M.r[f, x] for x in rows_of[f] if factor.configs[x][n] == v
        )

    model.c5 = pe.Constraint(
        [
            (f, i, v)
            for f, factor in factors.items()
            for i in factor.nodes
            for v in S[i]
        ],
        rule=c5_,
    )

    # The scenario log-likelihoods, with a term for each finite log-weight
    def c_rho_(M: Any, k: Any) -> Any:
        return M.rho[k] == float(beta[k]) + sum(
            float(factors[f].w[k, x]) * M.r[f, x] for f, x in FX if finite[f][k, x]
        )

    model.c_rho = pe.Constraint(K, rule=c_rho_)

    # A scenario in which the configuration of factor f has probability 0 is off
    def c_zero_(M: Any, k: Any, f: Any) -> Any:
        return M.z[k] <= sum(M.r[f, x] for x in rows_of[f] if finite[f][k, x])

    model.c_zero = pe.Constraint(
        [(k, f) for k in K for f in factors if not finite[f][k, rows_of[f]].all()],
        rule=c_zero_,
    )

    # The scaled likelihoods, which are 0 for the scenarios that are off
    def c_exp_(M: Any, k: Any) -> Any:
        return M.y[k] <= pe.exp(M.rho[k] - W)

    model.c_exp = pe.Constraint(K, rule=c_exp_)

    def c_yz_(M: Any, k: Any) -> Any:
        return M.y[k] <= y_ub[k] * M.z[k]

    model.c_yz = pe.Constraint(K, rule=c_yz_)

    # The user's constraints.  Those without nuisance variables hold in all
    # scenarios or in none, so they are imposed on q; the others can only hold
    # in the scenarios that are on.
    def lhs(M: Any, row: _QueryRow) -> Any:
        return sum(a * M.q[iv] for iv, a in row.coefs.items())

    def c_query_(M: Any, j: Any) -> Any:
        return lhs(M, q_rows[j]) <= float(q_rows[j].b[0])

    model.c_query = pe.Constraint(
        [j for j, row in enumerate(q_rows) if row.same and not row.always()[0]],
        rule=c_query_,
    )

    def c_bigm_(M: Any, j: Any, k: Any) -> Any:
        b = float(q_rows[j].b[k])
        return lhs(M, q_rows[j]) <= b + (q_rows[j].hi - b) * (1 - M.z[k])

    model.c_bigm = pe.Constraint(
        [
            (j, k)
            for j, row in enumerate(q_rows)
            if not row.same
            for k in np.flatnonzero(~row.always()).tolist()
        ],
        rule=c_bigm_,
    )

    # Some scenario is feasible and has nonzero probability
    model.c_feasible = pe.Constraint(expr=sum(model.z[k] for k in K) >= 1)

    # Maximize the sum of the scaled scenario likelihoods
    model.o = pe.Objective(expr=sum(model.y[k] for k in K), sense=pe.maximize)

    return model


class PyomoMMAPMINLPRepresentation(Representation):
    """The marginal MAP MINLP of a constrained MN/BN/DBN/HMM.

    The representation holds only query-independent data: the factor
    representation ``(S, X, assignment, w)`` of the (unrolled) Markov network,
    the variable-name map and the constraints.  :meth:`create_model` builds a
    fresh Pyomo model on every call.

    Attributes
    ----------
    S, X, assignment, w : dict
        The factor representation (see
        :mod:`conin.representations.pyomo.factor_repn.extract`).
    var_index_map : dict or None
        Node -> internal variable name, or ``None`` (nodes used as-is).
    pgm : GraphicalModel
        The model passed to the constraint applier (the MN, BN or unrolled BN/DBN).
    constraints : tuple
        The user constraints (families ``"pyomo"`` and ``"smoek"``).
    nodes : tuple
        The nodes of the (unrolled) model the MINLP ranges over.
    data : object or None
        The constrained model's application data.  The constraint functions
        see a copy of it with the fields of :meth:`constraint_data` set.

    Notes
    -----
    Nothing is mutated after construction, so one representation can serve
    several queries.

    The constraint functions are called on a model that has only the variables
    ``model.V(node, state)`` of all the nodes: query, evidence and nuisance.
    Their linear constraints are then written for each scenario.
    """

    kind = "pyomo_mmap_minlp"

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

    def _index(self, node: Any) -> Any:
        """The internal variable name of ``node``."""
        return node if self.var_index_map is None else self.var_index_map[node]

    def _check_query(
        self, variables: Iterable[Any] | None, evidence: Mapping[Any, Any]
    ) -> list[Any]:
        """Return the query nodes; raise if the query does not fit the model."""
        for node, value in evidence.items():
            if node not in self.nodes:
                raise InvalidInputError(f"Unknown evidence node {node!r}")
            if State(value) not in self.S[self._index(node)]:
                raise InvalidInputError(f"Node {node!r} has no state {value!r}")
        if variables is None:
            return [node for node in self.nodes if node not in evidence]
        query = list(dict.fromkeys(variables))
        for node in query:
            if node not in self.nodes:
                raise InvalidInputError(f"Unknown query variable {node!r}")
            if node in evidence:
                raise InvalidInputError(f"Query variable {node!r} is in the evidence")
        return query

    def _constraint_rows(
        self, *, evidence: Mapping[Any, Any], variables: Any
    ) -> list[LinearRow]:
        """Call the constraint functions, and return their linear constraints."""
        model = pe.ConcreteModel()
        model.q = pe.Var(
            [(i, v) for i, values in self.S.items() for v in values], within=pe.Binary
        )
        q = dict(model.q.items())
        model.V = PyomoVarWrapper(
            {
                (node, v): model.q[self._index(node), v]
                for node in self.nodes
                for v in self.S[self._index(node)]
            }
        )
        for node, value in evidence.items():
            model.V(node, State(value)).fix(1)

        model = apply_pyomo_constraints(
            pgm=self.pgm,
            constraints=self.constraints,
            model=model,
            data=merge_constraint_data(
                self.data,
                self.constraint_data(evidence=evidence or None, variables=variables),
            ),
        )
        own = [(self._index(node), State(value)) for node, value in evidence.items()]
        return linear_rows(model, q, own)

    def create_model(
        self,
        *,
        evidence: dict[Any, Any] | None = None,
        variables: Iterable[Any] | None = None,
        W: float | None = None,
    ) -> Any:
        """Build a fresh Pyomo model for one marginal MAP query.

        The nodes that are in neither ``variables`` nor ``evidence`` are summed
        out.  The model has variables and constraints for each of their
        configurations, so its size is exponential in their number.

        Parameters
        ----------
        evidence : dict, optional
            ``{node: state}``.
        variables : list, optional
            The query variables; ``None`` for every node that is not in the
            evidence (a MAP query).  The constraint functions see them as
            ``data.variables``.
        W : float, optional
            The shift of the scenario log-likelihoods.  It scales the
            objective but does not change the optimal solutions.  The
            default is ``log P(q)`` for a ``q`` found with a greedy search, or
            ``max_k (L[k] + U[k]) / 2`` if that search finds none with
            ``P(q) > 0``.

        Returns
        -------
        pyomo.environ.ConcreteModel
            ``model.V(node, state)`` are the indicators of the query variables.
            The log of the (unnormalized) marginal of a solution is
            ``value(model.W) + log(value(model.o))``, where each factor is
            scaled to sum to 1.

        Raises
        ------
        InvalidInputError
            If ``variables`` or ``evidence`` do not fit the model.
        InfeasibleQueryError
            If every scenario is found to be infeasible or to have probability
            zero while the model is built.  Otherwise, the model is infeasible
            if no assignment is feasible with nonzero probability.
        NotImplementedError
            For constraints that are not linear in ``model.V(...)``.
        """
        evidence = evidence or {}
        variables = None if variables is None else list(variables)
        query = self._check_query(variables, evidence)
        rows = (
            self._constraint_rows(evidence=evidence, variables=variables)
            if self.constraints
            else []
        )
        return _create_pyomo_mmap_minlp_model(
            S=self.S,
            X=self.X,
            assignment=self.assignment,
            w=self.w,
            query=[self._index(node) for node in query],
            evidence={self._index(n): State(value) for n, value in evidence.items()},
            rows=rows,
            var_index_map=self.var_index_map,
            W=W,
        )

"""The factor representation ``(S, J, v, w)`` of a Markov network.

Also the helpers that build it for the IP formulations: the BN -> MN skeleton
(:func:`skeleton_mn_of_bn`), the tuple-node name map
(:func:`tuple_var_index_map`) and :func:`factor_representation_of_mn`.
"""

from collections.abc import Iterable, Mapping, Sequence
from math import log
from typing import Any

from conin.exceptions import InvalidInputError
from conin.util import State
from conin.graphical_models import (
    DiscreteBayesianNetwork,
    DiscreteFactor,
    DiscreteMarkovNetwork,
)

# The factor representation (see extract_factor_representation_).
SDict = dict[Any, list[State]]
JDict = dict[str, list[int]]
VDict = dict[tuple[str, int, Any], State]
WDict = dict[tuple[str, int], float]


def _with_default_values(
    factor: DiscreteFactor, pgm_states: Mapping[Any, Sequence[Any]]
) -> DiscreteFactor:
    """Return ``factor`` with every assignment that its dict omits set to ``default_value``.

    Rows with weight zero are left out of the factor representation, so a
    sparse dict with ``default_value == 0`` (or a list) is returned as it is.
    """
    if not isinstance(factor.values, dict) or factor.default_value == 0:
        return factor
    values: dict[Any, float] = {}
    for assignment in factor.assignments(pgm_states):
        key = (
            assignment[0][1]
            if len(assignment) == 1
            else tuple(s for _, s in assignment)
        )
        values[key] = factor.values.get(key, factor.default_value)
    return DiscreteFactor(nodes=factor.nodes, values=values)


def _check_unique_variable_names(
    pgm_states: Mapping[Any, Any], var_index_map: Mapping[Any, Any]
) -> None:
    """Raise if two nodes are mapped to the same pyomo variable name."""
    # TODO: Use clash-free (e.g. integer) variable ids instead of raising.
    seen: dict[Any, Any] = {}
    for r in pgm_states:
        name = var_index_map[r]
        if name in seen:
            raise InvalidInputError(
                f"Nodes {seen[name]!r} and {r!r} both have the internal "
                f"variable name {name!r}; rename one of them to use the "
                "pyomo backend"
            )
        seen[name] = r


def extract_factor_representation(
    pgm: DiscreteMarkovNetwork,
) -> tuple[SDict, JDict, VDict, WDict]:
    return extract_factor_representation_(pgm.states, pgm.factors)


def extract_factor_representation_(
    pgm_states: Mapping[Any, Sequence[Any]],
    pgm_factors: Iterable[DiscreteFactor],
    var_index_map: dict[Any, Any] | None = None,
) -> tuple[SDict, JDict, VDict, WDict]:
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
    if var_index_map is None:
        var_index_map = {}

    if var_index_map:
        _check_unique_variable_names(pgm_states, var_index_map)
        S = {
            var_index_map[r]: [State(value=s) for s in values]
            for r, values in pgm_states.items()
        }
    else:
        S = {r: [State(value=s) for s in values] for r, values in pgm_states.items()}
    J: JDict = {}
    v: VDict = {}
    w: WDict = {}
    factor_nodes: dict[str, list[Any]] = {}
    for factor in pgm_factors:
        factor = _with_default_values(factor, pgm_states)
        # Create a string name for this factor
        vars = factor.nodes
        if var_index_map:
            i = "_".join(var_index_map[v] for v in vars)
        else:
            i = "_".join(vars)
        # Factors over different nodes must not share a name.
        if i in factor_nodes and factor_nodes[i] != list(vars):
            # TODO: Use clash-free (e.g. integer) factor ids instead of raising.
            raise InvalidInputError(
                f"Factors over {factor_nodes[i]} and {list(vars)} both have "
                f"the internal name {i!r}; the pyomo backend does not support "
                "factors with the same name"
            )
        # Another factor over the same nodes gets a name of its own, or it
        # would overwrite the first one's rows.
        if i in factor_nodes:
            k = 2
            while f"{i}#{k}" in factor_nodes:
                k += 1
            i = f"{i}#{k}"
        factor_nodes[i] = list(vars)

        # J
        size = len(factor.values)
        J[i] = list(range(size))

        if isinstance(factor.values, dict):
            indices = list(sorted(factor.values.keys()))

        # Compute values of assignments, normalizing if all values are zero
        if isinstance(factor.values, dict):
            values = [factor.values[index] for index in indices]
        else:
            values = factor.values
        total = sum(values)
        if total == 0.0:
            raise RuntimeError("Zero-valued factor")
            #values = [1 / len(values)] * size
            #total = 1.0

        # v
        if isinstance(factor.values, dict):
            if len(vars) == 1:
                for j, assignment in enumerate(indices):
                    value = factor.values[assignment]
                    if values[j] > 0:
                        for key in vars:
                            value = assignment
                            key = var_index_map.get(key, key)
                            v[i, j, key] = State(value)
            else:
                for j, assignment in enumerate(indices):
                    value = factor.values[assignment]
                    if values[j] > 0:
                        for k, key in enumerate(vars):
                            value = assignment[k]
                            key = var_index_map.get(key, key)
                            v[i, j, key] = State(value)
        else:
            for j, assignment in enumerate(factor.assignments(pgm_states)):
                if values[j] > 0:
                    for key, value in assignment:
                        key = var_index_map.get(key, key)
                        v[i, j, key] = State(value)

        # w
        for j in range(size):
            if values[j] > 0:
                w[i, j] = log(values[j] / total)

    return S, J, v, w


def factor_representation_of_mn(
    mn: DiscreteMarkovNetwork,
) -> tuple[SDict, JDict, VDict, WDict, dict[Any, Any] | None]:
    """Return ``(S, J, v, w, var_index_map)`` for a :class:`DiscreteMarkovNetwork`.

    Tuple nodes (e.g. the time-indexed nodes of an unrolled DBN) are mapped to
    flat names like ``"A_0"``; other nodes are used as-is.
    """
    var_index_map = tuple_var_index_map(mn.states)
    S, J, v, w = extract_factor_representation_(mn.states, mn.factors, var_index_map)
    return S, J, v, w, var_index_map


def skeleton_mn_of_bn(bn: DiscreteBayesianNetwork) -> DiscreteMarkovNetwork:
    """The Markov network skeleton used for the IP of a Bayesian network.

    It has one factor per CPD (no moralisation or variable elimination).
    """
    return DiscreteMarkovNetwork(
        states=bn.states, factors=[cpd.to_factor() for cpd in bn.cpds]
    )


def tuple_var_index_map(states: Mapping[Any, Any]) -> dict[Any, Any] | None:
    """Map tuple nodes (e.g. ``("A", 0)``) to flat names (``"A_0"``).

    Returns ``None`` when no node is a tuple, so the nodes are used as-is.
    """
    nodes_ = list(states.keys())
    if any(type(v) is tuple for v in nodes_):
        return {
            v: "_".join(str(i) for i in v) if type(v) is tuple else v for v in nodes_
        }
    return None

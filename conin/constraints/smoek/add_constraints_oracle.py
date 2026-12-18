from collections.abc import Mapping, Sequence
from typing import Any, Protocol

import pyomo.environ as pyo
from pyomo.core.expr.visitor import identify_variables

from conin.constraints.logic_ops import reduce
from conin.constraints.oracle import FactorOracleConstraint, oracle_constraint_fn
from .decorators import SmoekConstraint, build_smoek_model
from conin.util import try_import, State
from conin.util.var_wrapper import PyomoVarWrapper

with try_import() as smoek_available:
    import smoek


class _HMMStates(Protocol):
    """An HMM or its ``"matvec"`` representation: its state labels."""

    @property
    def hidden_states(self) -> list[Any]: ...

    @property
    def observable_states(self) -> list[Any]: ...


class _NodesAndStates(Protocol):
    """A model, or a :class:`StateSpace`: its nodes and their states."""

    @property
    def nodes(self) -> list[Any]: ...

    def states_of(self, node: Any) -> list[Any]: ...


class StateSpace:
    """The ``nodes`` and ``states_of`` of a (possibly unrolled) model.

    This is the part of a graphical model the smoek-constraint compiler
    reads.
    """

    def __init__(self, states: Mapping[Any, list[Any]]) -> None:
        self._states = dict(states)

    @property
    def nodes(self) -> list[Any]:
        return list(self._states)

    def states_of(self, node: Any) -> list[Any]:
        return self._states[node]

    @classmethod
    def of_hmm(cls, hmm: "_HMMStates", T: int) -> "StateSpace":
        """The nodes ``("H", t)`` and ``("E", t)`` of ``hmm`` unrolled over ``0..T-1``.

        ``hmm`` is anything with ``hidden_states`` and ``observable_states``
        (an HMM or its ``"matvec"`` representation).
        """
        states: dict[Any, list[Any]] = {}
        for t in range(T):
            states[("H", t)] = list(hmm.hidden_states)
            states[("E", t)] = list(hmm.observable_states)
        return cls(states)


def create_oracle_constraints_from_smoek(
    *,
    pgm: "_NodesAndStates",
    constraints: Sequence[SmoekConstraint],
    data: Any,
    name: str | None = None,
) -> list[FactorOracleConstraint]:
    """
    Convert a list of SmoekConstraints into a list with a single FactorOracleConstraint.

    This function:
    1. Takes a list of SmoekConstraints
    2. Generates a string representation of each constraint
    3. Composes these string representations into a function that returns True
       if all constraints are satisfied

    Parameters:
        pgm: The PGM model providing node/state information.
        constraints: A list of SmoekConstraints.
        data: Inference-time data passed to each constraint.
        name: Optional name for the resulting FactorOracleConstraint.

    Returns:
        A list with a single FactorOracleConstraint that evaluates all the smoek constraints

    Raises:
        NotImplementedError: If the constraints use a variable that they
            declare themselves (not a ``model.V(...)``).
    """
    if len(constraints) == 0:
        return []
    if all(c.logic is None for c in constraints):
        return _compile_plain(pgm=pgm, constraints=constraints, data=data, name=name)
    # The plain constraints compile into one predicate, and each combination
    # into the combination of its parts' predicates.
    plain = [c for c in constraints if c.logic is None]
    oracles = _compile_plain(pgm=pgm, constraints=plain, data=data) if plain else []
    oracles += [_compile_combination(pgm, c, data) for c in constraints if c.logic]
    if name is None:
        name = f"composite_{'_'.join(c.name for c in constraints)}"
    return [_combine_oracles("and", oracles, name, data)]


def _compile_combination(
    pgm: "_NodesAndStates", constraint: SmoekConstraint, data: Any
) -> FactorOracleConstraint:
    assert constraint.logic is not None
    op, parts = constraint.logic
    oracles = [
        create_oracle_constraints_from_smoek(pgm=pgm, constraints=[p], data=data)[0]
        for p in parts
    ]
    return _combine_oracles(op, oracles, constraint.name, data)


def _combine_oracles(
    op: str, oracles: list[FactorOracleConstraint], name: str, data: Any
) -> FactorOracleConstraint:
    """The factor oracle ``op`` of ``oracles`` (their scopes are lists)."""
    scopes = [
        list(o.nodes(data)) if callable(o.nodes) else list(o.nodes) for o in oracles
    ]
    nodes = sorted({n for scope in scopes for n in scope}, key=repr)

    def func(states: dict[Any, Any], data: Any = None) -> bool:
        return reduce(
            op,
            (
                o({n: states[n] for n in scope}, data)
                for o, scope in zip(oracles, scopes)
            ),
        )

    return FactorOracleConstraint(func=func, nodes=nodes, name=name)


def _compile_plain(
    *,
    pgm: "_NodesAndStates",
    constraints: Sequence[SmoekConstraint],
    data: Any,
    name: str | None = None,
) -> list[FactorOracleConstraint]:
    """The single factor oracle of plain (not combined) smoek ``constraints``."""
    smoek_model = build_smoek_model(constraints, data)

    # The generated function takes data if the first constraint does.
    num_args = constraints[0].num_args

    # Collect all nodes referenced in the constraints
    nodes_set: set[Any] = set()

    node_map = pyo.ComponentMap()
    pyomo_model = pyo.ConcreteModel()
    tmp: dict[tuple[Any, State], Any] = {}
    for k in pgm.nodes:
        for s in pgm.states_of(k):
            if type(s) is str:
                s_str = f'"{s}"'
            else:
                s_str = str(s)
            if type(k) is tuple:
                k_, t_ = k
                if type(k_) is str:
                    k_str = f'"{k_}"'
                else:
                    k_str = str(k_)
                pyomo_var_name = f"m_.V({k_str}, {t_}, {s_str})"
            else:
                if type(k) is str:
                    k_str = f'"{k}"'
                else:
                    k_str = str(k)
                pyomo_var_name = f"m_.V({k_str}, {s_str})"
            setattr(pyomo_model, pyomo_var_name, pyo.Var(name=pyomo_var_name))
            v = getattr(pyomo_model, pyomo_var_name)
            node_map[v] = k
            tmp[k, State(s)] = v

    pyomo_model.V = PyomoVarWrapper(tmp)

    pyomo_model = smoek.pymodel.pyomo.generate(
        model=smoek_model,
        data=data,
        pyomo_model=pyomo_model,
    )

    # Walk the expression trees to collect constraint strings and node references
    constraint_strings: list[str] = []
    for constraint_component in pyomo_model.component_objects(
        pyo.Constraint, active=True
    ):
        # Iterate through each constraint data object (handles indexed constraints)
        for index in constraint_component:
            constraint_data = constraint_component[index]

            # Skip inactive constraints
            if not constraint_data.active:
                continue

            constraint_strings.append(str(constraint_data.expr).replace("'", ""))

            for var in identify_variables(constraint_data.expr):
                if var not in node_map:
                    raise NotImplementedError(
                        f"A smoek constraint uses the variable {var.local_name}, "
                        "which the factor-oracle translation (used by variable "
                        "elimination, A*, rejection sampling and is_feasible) "
                        "does not support. "
                        'map_query(method="integer_program") supports smoek '
                        "constraints that declare their own variables, and "
                        'method="toulbar2" binary and bounded integer ones; '
                        "otherwise express the constraints with model.V(...) only."
                    )
                nodes_set.add(node_map[var])

    # Convert nodes_set to sorted list for deterministic ordering
    nodes = sorted(list(nodes_set))

    # Generate a single Python function as a string
    # This function will be compiled once and can be called many times
    function_code = _generate_constraint_function_code(constraint_strings, num_args)

    # Compile the function code
    namespace: dict[str, Any] = {}
    try:
        exec(function_code, namespace)
        composite_constraint_function = namespace["constraint_function"]
    except Exception as e:
        raise RuntimeError(
            f"Failed to compile constraint function: {e}\n\nGenerated code:\n{function_code}"
        )

    # Create name if not provided
    if name is None:
        constraint_names = [c.name for c in constraints]
        name = f"composite_{'_'.join(constraint_names)}"

    # Use the oracle_constraint_fn decorator to create the FactorOracleConstraint
    oracle_constraint = oracle_constraint_fn(nodes=nodes, name=name)(
        composite_constraint_function
    )

    return [oracle_constraint]


def _generate_constraint_function_code(
    constraint_strings: list[str], num_args: int
) -> str:
    """
    Generate Python function code that evaluates all constraints.

    Parameters:
        constraint_strings: List of constraint expression strings
        num_args: Number of arguments (1 or 2) for the function

    Returns:
        String containing Python function definition
    """
    # Build the function signature based on num_args
    if num_args == 1:
        signature = "def constraint_function(args):"
    else:
        signature = "def constraint_function(args, data=None):"

    # Build the V() helper function that maps m_.V() calls to actual state checks
    v_helper = '''
    class m_:
        @staticmethod
        def V(node, state, aux=None):
            """Return 1 if args[node] == state, else 0"""
            if aux is not None:
                node = (node,state)
                state = aux
            if node not in args:
                raise KeyError(f"Node {node} not found in args")
            return 1 if args.get(node) == state else 0
'''

    # Build the constraint check expression
    # Combine all constraints with 'and' operator
    if len(constraint_strings) == 1:
        constraint_check = f"    return ({constraint_strings[0]})"
    else:
        # Join constraints with ' and \\\n        ' for readability
        constraints_joined = ") and \\\n        (".join(constraint_strings)
        constraint_check = f"    return ({constraints_joined})"

    # Combine all parts
    function_code = f"{signature}\n{v_helper}\n{constraint_check}"

    return function_code

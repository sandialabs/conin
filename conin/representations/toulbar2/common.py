"""Shared toulbar2 representation code.

- :class:`Toulbar2FactorRepresentation`: the base class of the ``"toulbar2"``
  representations (it holds the UAI text and builds a fresh
  ``pytoulbar2.CFN`` per query);
- :class:`Toulbar2VarWrapper`: ``model.V(...)`` on a CFN;
- :func:`apply_toulbar2_constraints`: the single constraint applier for the
  toulbar2-backend families (``"toulbar2"`` and ``"smoek"``);
- :func:`add_smoek_constraints_to_toulbar2_model` and
  :func:`add_toulbar2_constraints`: the smoek -> toulbar2 linear translator.
"""

import os.path
import tempfile
from fractions import Fraction
from math import ceil, floor, gcd
from functools import reduce
from collections.abc import Iterable, Iterator, Sequence
from typing import Any

import munch
import pyomo.environ as pyo
from pyomo.repn import generate_standard_repn
from pyomo.common.collections import ComponentMap
from pyomo.common.timing import TicTocTimer

from conin.constraints.base import Constraint
from conin.constraints.disjunction import add_smoek_to_pyomo_block, smoek_available
from conin.constraints.smoek.decorators import SmoekConstraint, build_smoek_model
from conin.exceptions import InvalidInputError
from conin.graphical_models import DiscreteBayesianNetwork, DiscreteMarkovNetwork
from conin.graphical_models.base import StateSpace
from conin.io.uai import _uai_text
from conin.representations.base import Representation, apply_constraints
from conin.util import try_import, State
from conin.util.constraint_data import merge_constraint_data
from conin.util.var_wrapper import PyomoVarWrapper

with try_import() as pytoulbar2_available:
    import pytoulbar2

# toulbar2's exception for a problem without a solution (nothing is caught
# without pytoulbar2)
Contradiction: Any = pytoulbar2.pytb2.Contradiction if pytoulbar2_available else ()

#: A term of pytoulbar2's linear constraints: (variable index, value index, coef).
Term = tuple[int, int, float]

__all__ = [
    "Toulbar2VarWrapper",
    "apply_toulbar2_constraints",
    "Toulbar2FactorRepresentation",
    "add_smoek_constraints_to_toulbar2_model",
    "add_toulbar2_constraints",
]


class Toulbar2VarWrapper(object):
    """``model.V`` on a toulbar2 CFN.

    ``V(node, state, coef=1)`` (or ``V(name, t, state, coef=1)`` for the
    time-indexed node ``(name, t)``) returns the ``(variable index, value
    index, coef)`` triple used by pytoulbar2's linear-constraint API;
    ``V[node]`` returns the variable index.  Variables are numbered in
    ``pgm.nodes`` order and values in ``pgm.states_of(node)`` order, as in the
    UAI file.
    """

    def __init__(self, pgm: DiscreteMarkovNetwork | DiscreteBayesianNetwork) -> None:
        self._V = {name: i for i, name in enumerate(pgm.nodes)}
        self._V_state = {
            (name, state): i
            for name in pgm.nodes
            for i, state in enumerate(pgm.states_of(name))
        }

    def __len__(self) -> int:
        return len(self._V)

    def __call__(self, *args: Any, coef: float = 1) -> Term:
        if len(args) == 2:
            r, s = args
        elif len(args) == 3:
            r, i, s = args
            r = (r, i)
        else:
            raise TypeError(f"V() takes 2 or 3 arguments, got {len(args)}")

        return (self._V[r], self._V_state[r, s], coef)

    def __getitem__(self, r: Any) -> int:
        return self._V[r]

    def items(self) -> Iterator[tuple[Any, int]]:
        for k, v in self._V.items():
            yield k, v


def _apply_toulbar2_family(constraints: Iterable[Any], model: Any, data: Any) -> Any:
    for func in constraints:
        model = func(model, data)
    return model


def apply_toulbar2_constraints(
    *, pgm: StateSpace, constraints: Iterable[Constraint], model: Any, data: Any
) -> Any:
    """Apply constraints of a toulbar2-backend family to a toulbar2 ``model``.

    This is the single constraint applier for the ``"toulbar2"``
    representations.

    Parameters
    ----------
    pgm : GraphicalModel
        The model the constraints are written against (the MN, the BN, the
        unrolled BN of a DBN, or the DBN of an HMM).  The smoek translator
        reads its ``states_of``.
    constraints : sequence of Toulbar2Constraint or SmoekConstraint
        Constraints of the ``"toulbar2"`` and ``"smoek"`` families.
    model : pytoulbar2.CFN
        The model; constraint functions see ``model.V(...)``.
    data : munch.Munch
        Passed to each constraint function.

    Returns
    -------
    pytoulbar2.CFN
        The model with constraints added.

    Raises
    ------
    TypeError
        For constraints of another family.
    """
    return apply_constraints(
        constraints,
        {
            "toulbar2": lambda cons, m: _apply_toulbar2_family(cons, m, data),
            "smoek": lambda cons, m: add_smoek_constraints_to_toulbar2_model(
                pgm=pgm, constraints=cons, model=m, data=data
            ),
        },
        model,
        backend="toulbar2",
    )


class Toulbar2FactorRepresentation(Representation):
    """The toulbar2 cost function network of a constrained MN/BN/DBN/HMM.

    A ``pytoulbar2.CFN`` can't be copied, so the representation holds the
    evidence-independent intermediate: the UAI text of ``uai_model`` and the
    constraints.  :meth:`create_model` reads the text into a fresh CFN on
    every call, assigns the evidence and then applies the constraints.

    Attributes
    ----------
    uai_text : str
        The UAI text of ``uai_model`` (what :func:`conin.io.save_model` writes).
    uai_model : DiscreteMarkovNetwork or DiscreteBayesianNetwork
        The model the CFN is read from (the MN, the BN or the unrolled BN).
        Its ``nodes`` and ``states_of`` order fix the CFN variable and value
        indices.
    pgm : GraphicalModel
        The model passed to the constraint applier (the MN, the BN, the
        unrolled BN of a DBN, or the DBN of an HMM).
    constraints : tuple
        The user constraints (families ``"toulbar2"`` and ``"smoek"``).
    nodes : tuple
        The nodes of ``uai_model``.
    data : object or None
        The constrained model's application data.  The constraint functions
        see a copy of it with the fields of :meth:`constraint_data` set.

    Notes
    -----
    Nothing is mutated after construction, so one representation can serve
    several queries.
    """

    kind = "toulbar2"

    def __init__(
        self,
        *,
        uai_model: DiscreteMarkovNetwork | DiscreteBayesianNetwork,
        pgm: StateSpace,
        constraints: Iterable[Constraint],
        uai_text: str | None = None,
        data: Any = None,
    ) -> None:
        self.uai_model = uai_model
        self.uai_text = _uai_text(uai_model) if uai_text is None else uai_text
        self.pgm = pgm
        self.constraints = tuple(constraints)
        self.nodes = tuple(uai_model.nodes)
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
        verbose: int = -1,
        write_uai_file: str | None = None,
        timing: bool = False,
    ) -> Any:
        """Build a fresh ``pytoulbar2.CFN`` for one query.

        Parameters
        ----------
        evidence : dict, optional
            ``{node: state}``; each node is assigned with ``CFN.Assign``.
        variables : list, optional
            Passed to the constraint functions as ``data.variables``.
        verbose : int, optional
            The toulbar2 verbosity (``-1``: no messages).
        write_uai_file : str, optional
            Write the UAI text to this file (and read the CFN from it).
        timing : bool, optional
            Print timing information.

        Returns
        -------
        pytoulbar2.CFN
            With ``V`` (a :class:`Toulbar2VarWrapper`), ``states``
            (variable index -> states) and ``V_evidence`` (the assigned nodes).
        """
        if timing:  # pragma:nocover
            timer = TicTocTimer()
            timer.tic("toulbar2 create_model - START")

        if write_uai_file:
            model = self._read(write_uai_file, verbose)
        else:
            with tempfile.TemporaryDirectory() as tempdir:
                model = self._read(os.path.join(tempdir, "model.uai"), verbose)

        pgm = self.uai_model
        model.V = Toulbar2VarWrapper(pgm)
        model.states = {i: pgm.states_of(name) for i, name in enumerate(pgm.nodes)}

        model.V_evidence = set()
        if evidence:
            for k, v in evidence.items():
                model.Assign(model.V[k], pgm.states_of(k).index(v))
                model.V_evidence.add(k)

        if self.constraints:
            apply_toulbar2_constraints(
                pgm=self.pgm,
                constraints=self.constraints,
                model=model,
                data=merge_constraint_data(
                    self.data,
                    self.constraint_data(evidence=evidence, variables=variables),
                ),
            )

        if timing:  # pragma:nocover
            timer.toc("toulbar2 create_model - STOP")
        return model

    def _read(self, filename: str, verbose: int) -> Any:
        if not pytoulbar2_available:
            raise ImportError("pytoulbar2 is required to build a toulbar2 model")
        with open(filename, "w") as f:
            f.write(self.uai_text)
        _reset_toulbar2_input_format()
        model = pytoulbar2.CFN(verbose=verbose)
        model.Read(filename)
        return model


# pytoulbar2 keeps the format of the last file it read in global options and
# never clears them, so after a user reads e.g. a ``.cfn`` or ``.cfn.gz`` file
# with pytoulbar2, reading a plain UAI file fails ("wrong problem file format").
_TOULBAR2_INPUT_FORMAT_OPTIONS = (
    "bz2",
    "cfn",
    "gz",
    "lp",
    "opb",
    "qpbo",
    "wcnf",
    "xmlflag",
    "xz",
)


def _reset_toulbar2_input_format() -> None:
    option = pytoulbar2.pytb2.option
    for name in _TOULBAR2_INPUT_FORMAT_OPTIONS:
        if hasattr(option, name):
            setattr(option, name, False)


def add_smoek_constraints_to_toulbar2_model(
    *, pgm: StateSpace, constraints: Sequence[SmoekConstraint], model: Any, data: Any
) -> Any:
    """Translate smoek constraints into linear toulbar2 constraints.

    The constraints are generated on a block of a temporary Pyomo model with
    one variable per ``(node, state)`` of ``pgm`` and then added to ``model``
    with :func:`add_toulbar2_constraints`.

    Raises
    ------
    ImportError
        If smoek is not installed.
    NotImplementedError
        For a nonlinear constraint, or one that uses a continuous or
        unbounded variable that the smoek constraints declare themselves.
    """
    if not smoek_available:
        build_smoek_model(constraints, data)  # raises the ImportError

    pyomo_model = pyo.ConcreteModel()
    N = sum(len(pgm.states_of(k)) for k, _ in model.V.items())
    # Binary, so that the big-M transformation of logical combinations can
    # bound the constraints.
    pyomo_model.V_conin_temp = pyo.Var(pyo.RangeSet(0, N - 1), domain=pyo.Binary)

    pyomo_model.V_to_tb2 = ComponentMap()
    tmp: dict[tuple[Any, State], Any] = {}
    ctr = 0
    for k, _ in model.V.items():
        for s in pgm.states_of(k):
            pyomo_model.V_to_tb2[pyomo_model.V_conin_temp[ctr]] = model.V(k, s)
            tmp[k, State(s)] = pyomo_model.V_conin_temp[ctr]
            ctr += 1

    pyomo_model.V = PyomoVarWrapper(tmp)

    # A block of their own, so that the names the smoek constraints choose
    # cannot replace V_to_tb2 or V_conin_temp.
    pyomo_model.smoek_constraints = pyo.Block()
    add_smoek_to_pyomo_block(
        list(constraints), pyomo_model.smoek_constraints, pyomo_model, data
    )
    add_toulbar2_constraints(model=model, pyomo_model=pyomo_model)
    return model


def add_toulbar2_constraints(model: Any, pyomo_model: Any) -> Any:
    """
    Add constraints from a Pyomo model to a Toulbar2 model.

    This function iterates through all constraints in the Pyomo model and adds
    them to the Toulbar2 model. Only linear constraints are supported.

    A variable in ``pyomo_model.V_to_tb2`` is the toulbar2 term it maps to.
    Any other variable (one that smoek constraints declare themselves) must
    be binary or integer with finite bounds: it becomes a new toulbar2
    variable with the values ``lb..ub`` and no cost, the same one in every
    constraint that uses it.

    Parameters
    ----------
    model : pytoulbar2.CFN
        The Toulbar2 constraint satisfaction network model.
    pyomo_model : pyomo.environ.ConcreteModel
        The Pyomo optimization model containing constraints to be added.

    Returns
    -------
    pytoulbar2.CFN
        The Toulbar2 model with added constraints.

    Raises
    ------
    NotImplementedError
        If a nonlinear constraint is encountered, or a continuous or
        unbounded variable that is not in ``pyomo_model.V_to_tb2``.
    InvalidInputError
        For an integer variable without an integer between its bounds.

    Notes
    -----
    This function converts linear Pyomo constraints (equality and inequality) to
    Toulbar2 weighted constraints. The conversion handles:
    - Linear equality constraints (a*x + b*y + ... == c)
    - Linear inequality constraints (a*x + b*y + ... <= c or >= c)

    Nonlinear constraints will raise an exception.
    """
    # The toulbar2 variable of each variable that is not in V_to_tb2
    new_variables = ComponentMap()

    # Iterate through all constraint components in the Pyomo model
    for constraint_component in pyomo_model.component_objects(
        pyo.Constraint, active=True
    ):
        # Iterate through each constraint data object (handles indexed constraints)
        for index in constraint_component:
            constraint_data = constraint_component[index]

            # Skip inactive constraints
            if not constraint_data.active:
                continue

            # Get the constraint body expression
            body = constraint_data.body
            lower = constraint_data.lower
            upper = constraint_data.upper

            # Generate standard representation to check linearity and extract coefficients
            repn = generate_standard_repn(body)

            # Check if the constraint is nonlinear
            if repn.nonlinear_expr is not None:
                raise NotImplementedError(
                    f"Nonlinear constraint detected: {constraint_component.name}[{index}]. "
                    "Only linear constraints are supported when adding Pyomo constraints to Toulbar2."
                )

            # Check for quadratic terms
            if repn.quadratic_vars:
                raise NotImplementedError(
                    f"Quadratic constraint detected: {constraint_component.name}[{index}]. "
                    "Only linear constraints are supported when adding Pyomo constraints to Toulbar2."
                )

            # Extract linear terms: coefficients and variables
            # repn.linear_vars is a tuple of variables
            # repn.linear_coefs is a tuple of coefficients
            # repn.constant is the constant term

            variables: list[Term] = []
            coefficients: list[float] = []

            for var, coef in zip(repn.linear_vars, repn.linear_coefs):
                if var in pyomo_model.V_to_tb2:
                    variables.append(pyomo_model.V_to_tb2[var])
                    coefficients.append(float(coef))
                    continue
                if var not in new_variables:
                    new_variables[var] = _add_toulbar2_variable(model, var)
                # var is the sum of value * [var == value] over its values
                index, values = new_variables[var]
                for value in values:
                    variables.append((index, value, 1))
                    coefficients.append(float(coef) * value)

            constant = float(repn.constant) if repn.constant is not None else 0.0

            # Convert the constraint to Toulbar2 format
            # Toulbar2 uses weighted constraints where violations have costs

            if lower is not None and upper is not None:
                # Equality constraint or range constraint
                if lower == upper:
                    # Equality: sum(coef[i] * var[i]) == rhs
                    # Convert to: sum(coef[i] * var[i]) - rhs == 0
                    rhs = float(lower) - constant
                    _add_toulbar2_linear_constraint(
                        model,
                        variables,
                        coefficients,
                        rhs,
                        operator="==",
                        name=f"{constraint_component.name}[{index}]",
                    )
                else:
                    # Range constraint: lower <= sum(coef[i] * var[i]) <= upper
                    # Split into two inequality constraints
                    rhs_lower = float(lower) - constant
                    rhs_upper = float(upper) - constant
                    _add_toulbar2_linear_constraint(
                        model,
                        variables,
                        coefficients,
                        rhs_lower,
                        operator=">=",
                        name=f"{constraint_component.name}[{index}]_lower",
                    )
                    _add_toulbar2_linear_constraint(
                        model,
                        variables,
                        coefficients,
                        rhs_upper,
                        operator="<=",
                        name=f"{constraint_component.name}[{index}]_upper",
                    )
            elif lower is not None:
                # Lower bound only: sum(coef[i] * var[i]) >= lower
                rhs = float(lower) - constant
                _add_toulbar2_linear_constraint(
                    model,
                    variables,
                    coefficients,
                    rhs,
                    operator=">=",
                    name=f"{constraint_component.name}[{index}]",
                )
            elif upper is not None:
                # Upper bound only: sum(coef[i] * var[i]) <= upper
                rhs = float(upper) - constant
                _add_toulbar2_linear_constraint(
                    model,
                    variables,
                    coefficients,
                    rhs,
                    operator="<=",
                    name=f"{constraint_component.name}[{index}]",
                )

    return model


def _add_toulbar2_variable(model: Any, var: Any) -> tuple[int, list[int]]:
    """Add a toulbar2 variable for the integer Pyomo variable ``var``.

    Returns its index and its values (``lb..ub``; toulbar2's linear
    constraints and solutions use the values of a numeric domain).

    Raises
    ------
    NotImplementedError
        If ``var`` is continuous or has an infinite bound.
    InvalidInputError
        If no integer lies between its bounds.
    """
    if not var.is_integer():
        problem = "is continuous"
    elif var.lb is None or var.ub is None:
        problem = "has no finite bounds"
    else:
        values = list(range(ceil(var.lb), floor(var.ub) + 1))
        if not values:
            raise InvalidInputError(
                f"The smoek variable {var.local_name} is integer, but no integer "
                f"lies between its bounds ({var.lb}, {var.ub})."
            )
        # The full name: the indicator variables of disjunctions share a
        # local name.
        return model.AddVariable(f"smoek_{var.name}", values), values
    raise NotImplementedError(
        f"A smoek constraint uses the variable {var.local_name}, which "
        f"{problem}; the toulbar2 translation supports only binary and bounded "
        "integer variables that smoek constraints declare themselves. Use "
        'map_query(method="integer_program"), or declare it as a binary or '
        "bounded integer variable."
    )


def _scale_to_integers(
    coefficients: list[float], rhs: float, max_denominator: int = 10**6
) -> tuple[list[int], int, float]:
    """
    Scale floating-point coefficients and RHS to integers while preserving precision.

    This function finds an appropriate scaling factor to convert all floating-point
    values to integers without losing significant precision.

    Parameters
    ----------
    coefficients : list of float
        The coefficients to scale.
    rhs : float
        The right-hand side value to scale.
    max_denominator : int, optional
        Maximum denominator to use when converting to fractions (default: 10^6).

    Returns
    -------
    tuple
        (scaled_coefficients, scaled_rhs, scale_factor)
        - scaled_coefficients: list of int
        - scaled_rhs: int
        - scale_factor: float (the factor used for scaling)

    Notes
    -----
    The function uses the Fraction class to find the least common multiple of
    denominators, then scales all values to integers.
    """
    # Convert all values to Fractions to get exact rational representations
    # Limit the denominator to avoid extremely large integers
    all_values = coefficients + [rhs]
    fractions = [
        Fraction(float(v)).limit_denominator(max_denominator) for v in all_values
    ]

    # Find the LCM of all denominators
    denominators = [f.denominator for f in fractions]

    def lcm(a: int, b: int) -> int:
        return abs(a * b) // gcd(a, b)

    lcm_denom = reduce(lcm, denominators)

    # Scale all values by the LCM to get integers
    scaled_coefficients = [
        int(fractions[i] * lcm_denom) for i in range(len(coefficients))
    ]
    scaled_rhs = int(fractions[-1] * lcm_denom)

    # Simplify by finding GCD of all scaled values to reduce magnitude
    all_scaled = scaled_coefficients + [scaled_rhs]
    # Filter out zeros before computing GCD
    non_zero_values = [v for v in all_scaled if v != 0]

    if non_zero_values:
        common_gcd = reduce(gcd, non_zero_values)
        if common_gcd > 1:
            scaled_coefficients = [c // common_gcd for c in scaled_coefficients]
            scaled_rhs = scaled_rhs // common_gcd
            # The values are now scaled by lcm_denom / common_gcd, which is
            # less than 1 if they were integers with a common factor.
            return scaled_coefficients, scaled_rhs, lcm_denom / common_gcd

    return scaled_coefficients, scaled_rhs, float(lcm_denom)


def _add_toulbar2_linear_constraint(
    model: Any,
    variables: Sequence[Term],
    coefficients: list[float],
    rhs: float,
    operator: str,
    name: str | None = None,
) -> None:
    """
    Helper function to add a linear constraint to a Toulbar2 model.

    Parameters
    ----------
    model : pytoulbar2.CFN
        The Toulbar2 model.
    variables : list
        List of Pyomo variables involved in the constraint.
    coefficients : list
        List of coefficients for each variable.
    rhs : float
        Right-hand side value of the constraint.
    operator : str
        Type of constraint: '==', '<=' or '>='
    name : str, optional
        Name of the constraint for debugging.
    """
    # Convert coefficients and rhs to integers with proper scaling
    # Toulbar2 works with integer costs, so we need to scale floating point values
    int_coefficients, int_rhs, scale_factor = _scale_to_integers(coefficients, rhs)

    assert len(variables) == len(int_coefficients)
    variables_ = []
    for i, v in enumerate(variables):
        index, value, _ = v
        variables_.append((index, value, int_coefficients[i]))

    try:
        model.AddGeneralizedLinearConstraint(variables_, operator, int_rhs)
    except Contradiction:
        # The constraint cannot be satisfied (with the evidence): the CFN has
        # no solution, which the solver reports as such.
        raise
    except AttributeError:
        raise NotImplementedError(
            f"Toulbar2 model does not have AddGeneralizedLinearConstraint method. "
            f"Please ensure you are using a compatible version of pytoulbar2. "
            f"Constraint: {name}, vars={variables}, coefs={int_coefficients}, "
            f"op={operator}, rhs={int_rhs}"
        )
    except Exception as e:
        raise RuntimeError(f"Failed to add constraint '{name}' to Toulbar2 model: {e}")

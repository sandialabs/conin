"""
Decorators for smoek constraint definition using smoek expressions.

This module provides decorators that allow users to define constraints using
natural algebraic syntax (e.g., model.V("A", 0) + model.V("B", 1) <= 10)
which are then translated to Pyomo or Toulbar2 constraint declarations.
"""

import inspect
from collections.abc import Callable, Sequence
from typing import Any, overload

from conin.constraints.base import Constraint, decorate
from conin.exceptions import InvalidInputError
from conin.constraints.smoek.bridge import ConinVarNode
from conin.util import try_import

with try_import() as smoek_available:
    import smoek


class ConinV:
    """
    A callable class that provides the V() interface for accessing conin variables.

    This class defines the V attribute that can be called to return
    ConinVarNode instances, allowing users to write constraint functions
    using smoek's algebraic syntax.
    """

    def __call__(self, *args: Any) -> ConinVarNode:
        """
        Access conin variables as smoek expression nodes.

        Supports both 2-arg form V(node, state) and 3-arg form V(node, time, state).

        Args:
            *args: Either (node, state) or (node, time, state)

        Returns:
            ConinVarNode that can participate in smoek expression building

        Raises:
            TypeError: If number of arguments is not 2 or 3
        """
        if len(args) == 2:
            node, state = args
            return ConinVarNode(node, state)
        elif len(args) == 3:
            node, time, state = args
            return ConinVarNode(node, state, time=time)
        else:
            raise TypeError(f"V() takes 2 or 3 arguments, got {len(args)}")


class SmoekConstraint(Constraint):
    """
    Constraint class for smoek constraints.

    Wraps a user function that adds constraints to a Smoek model.
    """

    family = "smoek"

    func: Callable[..., Any]
    num_args: int
    name: str
    logic: tuple[str, tuple["SmoekConstraint", ...]] | None
    """For a logical combination (:mod:`conin.constraints.logic`), the
    operator and the parts; ``func`` then adds nothing, and the translations
    combine the parts."""

    def __init__(
        self,
        func: Callable[..., Any],
        name: str | None = None,
        *,
        logic: tuple[str, tuple["SmoekConstraint", ...]] | None = None,
    ) -> None:
        """
        Initialize the constraint.

        Args:
            func: User function that returns expression(s)
            name: Optional constraint name (defaults to function name)
        """
        num_args = len(inspect.signature(func).parameters)
        if num_args > 2:
            raise InvalidInputError(
                "Smoek constraint defined with more than 2 arguments"
            )

        self._set(
            func=func,
            num_args=num_args,
            name=name if name else func.__name__,
            logic=logic,
        )

    def __call__(self, model: Any, data: Any) -> None:
        """
        Apply the constraint to the model.

        Args:
            model: Pyomo or Toulbar2 model being constructed
            data: Optional data for constraint

        Returns:
            Modified model
        """
        # Create a smoek model with V() method
        if hasattr(model, "V"):
            if not isinstance(model.V, ConinV):
                raise TypeError(
                    f"A model attribute 'V' exists (model_type={type(model)} "
                    f"V_type={type(model.V)}). Smoek constraints reserve the 'V' "
                    "attribute for access to Conin nodes"
                )
        else:
            model.V = ConinV()

        # Call user function to get expression tree(s)
        if self.num_args == 1:
            result = self.func(model)
        else:
            result = self.func(model, data)

        if hasattr(model, "_conin_con_count"):
            count = model._conin_con_count
        else:
            count = model._conin_con_count = 0

        if (
            isinstance(result, smoek.core.model.constr_components.Constraint)
            or type(result) is smoek.core.expr.nodes.BinaryLogicalExprNode
        ):
            result = [result]

        if isinstance(result, list):
            for expr in result:
                count += 1
                if type(expr) is smoek.core.expr.nodes.BinaryLogicalExprNode:
                    con = smoek.constraint().expr(expr)
                else:
                    con = expr
                setattr(model, f"c_conin_{count}", con)

        model._conin_con_count = count


@overload
def smoek_constraint_fn(
    func: Callable[..., Any], /, *, name: str | None = None
) -> SmoekConstraint: ...


@overload
def smoek_constraint_fn(
    func: None = None, /, *, name: str | None = None
) -> Callable[[Callable[..., Any]], SmoekConstraint]: ...


def smoek_constraint_fn(
    func: Callable[..., Any] | None = None, /, *, name: str | None = None
) -> SmoekConstraint | Callable[[Callable[..., Any]], SmoekConstraint]:
    """
    Decorator for defining smoek constraints.

    Allows users to define constraints using natural algebraic syntax with
    smoek expressions. The constraint function should return a smoek expression
    or list of expressions. The inference backend automatically determines
    whether to translate to Pyomo or Toulbar2 format.

    Use it as ``@smoek_constraint_fn`` or, to set the name,
    ``@smoek_constraint_fn(name=...)``.

    Args:
        func: The constraint function, when used without arguments
        name: Optional name for the constraint (defaults to function name)

    Returns:
        Decorator function that wraps user function in SmoekConstraint

    Example::

        from conin import smoek_constraint_fn

        @smoek_constraint_fn
        def my_constraint(model, data):
            return model.V("A", 0) + model.V("B", 0) <= 1

        @smoek_constraint_fn(name="at_most_one")
        def multi_constraint(model, data):
            return [
                model.V("A", s) + model.V("B", s) <= 1
                for s in [0, 1, 2]
            ]

        cpgm = ConstrainedGraphicalModel(pgm, constraints=my_constraint)
        result = map_query(cpgm, method="integer_program", evidence=...)
        result = map_query(cpgm, method="toulbar2", evidence=...)
    """

    def decorator(func: Callable[..., Any]) -> SmoekConstraint:
        return SmoekConstraint(func=func, name=name)

    return decorate(func, decorator, "smoek_constraint_fn")


def build_smoek_model(constraints: Sequence[SmoekConstraint], data: Any) -> Any:
    """Run the smoek ``constraints`` on a new smoek model and return it.

    This is the first step of every translation of smoek constraints
    (to Pyomo, to toulbar2, or to a factor oracle).

    Raises
    ------
    ImportError
        If smoek is not installed.
    TypeError
        If an element of ``constraints`` is not an :class:`SmoekConstraint`.
    """
    if not smoek_available:
        raise ImportError(
            "The smoek package must be installed to use smoek constraints "
            "(pip install smoek)."
        )
    for i, constraint in enumerate(constraints):
        if not isinstance(constraint, SmoekConstraint):
            raise TypeError(
                f"Element {i} is not an SmoekConstraint, got {type(constraint)}"
            )
    smoek_model = smoek.model()
    for constraint in constraints:
        constraint(smoek_model, data)
    smoek_model._update_smoek_components()
    return smoek_model

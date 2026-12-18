import inspect
from collections.abc import Callable
from typing import Any, overload

from conin.exceptions import InvalidInputError

from .base import Constraint, decorate


class PyomoConstraint(Constraint):

    family = "pyomo"

    func: Callable[..., Any]
    num_args: int
    name: str
    logic: tuple[str, tuple["PyomoConstraint", ...]] | None
    """For a logical combination (:mod:`conin.constraints.logic`), the
    operator and the parts."""

    def __init__(
        self,
        func: Callable[..., Any],
        name: str | None = None,
        *,
        logic: tuple[str, tuple["PyomoConstraint", ...]] | None = None,
    ) -> None:
        num_args = len(inspect.signature(func).parameters)
        if num_args > 2:
            raise InvalidInputError(
                "Pyomo constraint defined with more than 2 arguments"
            )

        # If no name is provided, use the function's name
        self._set(
            func=func,
            num_args=num_args,
            name=name if name is not None else func.__name__,
            logic=logic,
        )

    def __call__(self, model: Any, data: Any) -> Any:
        if self.num_args == 1:
            model_ = self.func(model)
        else:
            model_ = self.func(model, data)
        return model if model_ is None else model_


@overload
def pyomo_constraint_fn(
    func: Callable[..., Any], /, *, name: str | None = None
) -> PyomoConstraint: ...


@overload
def pyomo_constraint_fn(
    func: None = None, /, *, name: str | None = None
) -> Callable[[Callable[..., Any]], PyomoConstraint]: ...


def pyomo_constraint_fn(
    func: Callable[..., Any] | None = None, /, *, name: str | None = None
) -> PyomoConstraint | Callable[[Callable[..., Any]], PyomoConstraint]:
    """
    Decorator that wraps a function in a PyomoConstraint.

    Use it as ``@pyomo_constraint_fn`` or, to set the name,
    ``@pyomo_constraint_fn(name=...)``.

    The function gets the Pyomo model of the integer program and adds its
    components to it as attributes.  Their names must not be taken: a
    component assigned to a name that CONIN or an earlier constraint already
    used would replace that component, so applying the constraint raises
    :class:`~conin.exceptions.InvalidInputError` instead.
    """

    def decorator(func: Callable[..., Any]) -> PyomoConstraint:
        """
        The actual decorator that wraps the user constraint function in a PyomoConstraint class.
        """
        return PyomoConstraint(func=func, name=name)

    return decorate(func, decorator, "pyomo_constraint_fn")

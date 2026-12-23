"""Validating the keyword arguments of the functions that are not query methods.

The MVR queries (``mvr_stopped_sample``, ``mvr_satisfaction_probability``, ...) and
``supervised_learning`` have no ``method`` to dispatch on, so their options
are their own keyword arguments rather than an options class.
:func:`validated` checks them against the function's annotations with
pydantic, with the rules and messages of the options classes: an unknown
keyword raises ``TypeError``, and a value of the wrong type or out of range
(``Annotated[int, Field(ge=1)]``) raises ``InvalidInputError``.  Only the
keyword-only arguments are checked, except those named in ``skip`` (checked
by the function, e.g. against the model); the model and data are checked by
the function.
"""

import functools
import inspect
from collections.abc import Callable
from typing import Any, TypeVar

import numpy as np
from pydantic import ConfigDict, ValidationError, create_model

from .registry import _invalid

F = TypeVar("F", bound=Callable[..., Any])
_KW = inspect.Parameter.KEYWORD_ONLY


def validated(function: F | None = None, *, skip: tuple[str, ...] = ()) -> Any:
    """``function``, with its keyword-only arguments checked on each call.

    The checker is built on the first call, so the annotations (e.g.
    ``torch.dtype``) are resolved only when the function runs.  Use as
    ``@validated`` or ``@validated(skip=("target",))``.
    """
    if function is None:
        return functools.partial(validated, skip=skip)
    what = function.__name__
    signature = inspect.signature(function)
    names = [
        name
        for name, p in signature.parameters.items()
        if p.kind is inspect.Parameter.KEYWORD_ONLY and name not in skip
    ]
    checker: list[Any] = []

    @functools.wraps(function)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        unknown = sorted(set(kwargs) - set(signature.parameters))
        if unknown:
            takes = [n for n, p in signature.parameters.items() if p.kind is _KW]
            raise TypeError(
                f"Unexpected options for {what}: {', '.join(unknown)} "
                f"(it takes: {', '.join(takes) or 'no options'})"
            )
        if not checker:
            checker.append(_checker(function, names))
        given = {
            k: (v.item() if isinstance(v, np.generic) else v)
            for k, v in kwargs.items()
            if k in names
        }
        try:
            checked = checker[0].model_validate(given)
        except ValidationError as error:
            raise _invalid(error, what) from None
        return function(*args, **{**kwargs, **dict(checked)})

    return wrapper


def _checker(function: Callable[..., Any], names: list[str]) -> Any:
    hints = inspect.get_annotations(function, eval_str=True)
    defaults = inspect.signature(function).parameters
    fields: dict[str, Any] = {
        name: (hints.get(name, Any), defaults[name].default) for name in names
    }
    return create_model(
        f"{function.__name__}_arguments",
        __config__=ConfigDict(
            extra="forbid", strict=True, arbitrary_types_allowed=True
        ),
        **fields,
    )

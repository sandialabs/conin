"""Options of CONIN's tasks: one validated class per (task, method).

A task is a kind of query or algorithm (``"map"`` for
:func:`~conin.algorithms.inference.map_query`, ``"log_probability"`` for
:func:`~conin.algorithms.scoring.log_probability_query`); each task's classes
are in its module (:mod:`.inference`, :mod:`.scoring`), built from shared
mixins, and :data:`OPTIONS` maps ``(task, method)`` to its class.

Users pass options as keywords (``map_query(..., solver="glpk")``) or as an
object (``map_query(..., options=IntegerProgramMapOptions(solver="glpk"))``).
Each field says when it applies (``applies=``, see :mod:`conin.options.when`):

* an unknown option raises ``TypeError`` when the options are built;
* an option set where it does not apply raises ``InvalidInputError`` before
  the query runs (:func:`start`);
* CONIN reading an option that does not apply, or not reading one that does,
  raises :class:`OptionsBugError` (:func:`finish`): the table and the code
  disagree.
"""

import typing
from typing import Any

from pydantic import ValidationError

from conin.exceptions import InvalidInputError

from .base import Options, OptionsBugError, finish, opt, start
from .inference import (
    AStarMapOptions,
    IntegerProgramMapOptions,
    MVRViterbiMapOptions,
    Toulbar2MapOptions,
    VariableEliminationMapOptions,
    ViterbiMapOptions,
)
from .scoring import VariableEliminationLogProbabilityOptions
from .when import Context, Not, OneOf, When

OPTIONS: dict[tuple[str, str], type[Options]] = {
    ("map", "integer_program"): IntegerProgramMapOptions,
    ("map", "toulbar2"): Toulbar2MapOptions,
    ("map", "variable_elimination"): VariableEliminationMapOptions,
    ("map", "a_star"): AStarMapOptions,
    ("map", "viterbi"): ViterbiMapOptions,
    ("map", "mvr_viterbi"): MVRViterbiMapOptions,
    (
        "log_probability",
        "variable_elimination",
    ): VariableEliminationLogProbabilityOptions,
}
"""(task, method) -> its options class."""

__all__ = [
    "AStarMapOptions",
    "Context",
    "IntegerProgramMapOptions",
    "MVRViterbiMapOptions",
    "Not",
    "OPTIONS",
    "OneOf",
    "Options",
    "OptionsBugError",
    "Toulbar2MapOptions",
    "VariableEliminationLogProbabilityOptions",
    "VariableEliminationMapOptions",
    "ViterbiMapOptions",
    "When",
    "finish",
    "opt",
    "options_table",
    "parse",
    "start",
    "with_default",
]


def parse(
    task: str,
    method: str,
    options: Options | None,
    keywords: dict[str, Any],
    what: str,
) -> Options:
    """Return the options of ``(task, method)`` from an object or keywords.

    Raises
    ------
    TypeError
        For an unknown option, an object of another class, or both an
        object and keywords.
    InvalidInputError
        For an option value of the wrong type or out of range.
    """
    cls = OPTIONS[(task, method)]
    if options is not None:
        if keywords:
            raise TypeError(f"{what} takes options= or option keywords, not both")
        if type(options) is not cls:
            raise TypeError(
                f"{what} takes options of class {cls.__name__}, "
                f"not {type(options).__name__}"
            )
        # A fresh copy, so that one object can be used for several queries.
        return cls.model_validate(options.model_dump(exclude_unset=True))
    try:
        return cls.model_validate(keywords)
    except ValidationError as error:
        unknown = [
            str(e["loc"][0]) for e in error.errors() if e["type"] == "extra_forbidden"
        ]
        if unknown:
            raise TypeError(
                f"Unexpected options for {what}: {', '.join(unknown)} "
                f"(it takes: {', '.join(cls.model_fields) or 'no options'})"
            ) from None
        raise _invalid(error, what) from None


def _invalid(error: ValidationError, what: str) -> InvalidInputError:
    details = "; ".join(
        (
            f"{'.'.join(map(str, e['loc'])) or 'options'}={e['input']!r}: {e['msg']}"
            if e["loc"]
            else e["msg"].removeprefix("Value error, ")
        )
        for e in error.errors()
    )
    return InvalidInputError(f"Invalid options for {what}: {details}")


def with_default(options: Options, what: str, **values: Any) -> Options:
    """``options`` with ``values`` for the options the user left unset.

    For defaults that are resolved per query (e.g. the MIP solver found),
    so that the ``applies`` conditions and the class's rules see the value
    that is used.
    """
    given = options.model_dump(exclude_unset=True)
    try:
        return type(options).model_validate(
            {**{k: v for k, v in values.items() if k not in given}, **given}
        )
    except ValidationError as error:
        raise _invalid(error, what) from None


def options_table(cls: type[Options]) -> str:
    """The options of ``cls`` as an RST list table (for the docs).

    One row per option: name, type, default, when it applies, description.
    """
    rows = [
        "   * - Option\n     - Type\n     - Default\n     - Applies\n     - Description"
    ]
    for name, field in cls.model_fields.items():
        choices = typing.get_args(field.annotation)
        if typing.get_origin(field.annotation) is typing.Literal:
            annotation = " | ".join(map(repr, choices))
        else:
            annotation = getattr(field.annotation, "__name__", None) or str(
                field.annotation
            ).replace("typing.", "")
        condition = cls._condition(name)
        rows.append(
            f"   * - ``{name}``\n     - ``{annotation}``\n     - ``{field.default!r}``"
            f"\n     - {'when ' + str(condition) if condition else 'always'}"
            f"\n     - {field.description or ''}"
        )
    if len(rows) == 1:
        return "No options.\n"
    return ".. list-table::\n   :header-rows: 1\n\n" + "\n".join(rows) + "\n"

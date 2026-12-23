"""The options classes by (task, method), and building options from a query's arguments."""

from typing import Any

from pydantic import ValidationError

from conin.exceptions import InvalidInputError

from .base import Options
from .inference import (
    AStarMapOptions,
    IntegerProgramMapOptions,
    MVRViterbiMapOptions,
    Toulbar2MapOptions,
    VariableEliminationMapOptions,
    ViterbiMapOptions,
)
from .learning import (
    MCEMLearnOptions,
    MVRBaumWelchLearnOptions,
    MVRGeneralizedEMLearnOptions,
)
from .scoring import VariableEliminationLogProbabilityOptions
from .sampling import (
    FFBSSampleOptions,
    ForwardSampleOptions,
    MVRFFBSSampleOptions,
    RejectionSampleOptions,
)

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
    ("learn", "mvr_baum_welch"): MVRBaumWelchLearnOptions,
    ("learn", "mvr_generalized_em"): MVRGeneralizedEMLearnOptions,
    ("learn", "mcem"): MCEMLearnOptions,
    ("sample", "forward"): ForwardSampleOptions,
    ("sample", "rejection"): RejectionSampleOptions,
    ("sample", "ffbs"): FFBSSampleOptions,
    ("sample", "mvr_ffbs"): MVRFFBSSampleOptions,
}
"""(task, method) -> its options class."""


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
    """One message for the errors of ``error``, one part per option.

    A value that fits no member of a union (``str | torch.device``) gives one
    pydantic error per member, located at the member's name (``device.str``);
    those are joined under the option's name.  Other errors keep their
    location, e.g. ``update.1`` for an element of a tuple.
    """
    by_option: dict[str, list[str]] = {}
    inputs: dict[str, Any] = {}
    for e in error.errors():
        if not e["loc"]:
            by_option.setdefault("", []).append(e["msg"].removeprefix("Value error, "))
            continue
        # Keep the indices (``update.1``); drop the union members' names.
        name = ".".join(
            str(part)
            for i, part in enumerate(e["loc"])
            if i == 0 or isinstance(part, int)
        )
        inputs.setdefault(name, e["input"])
        by_option.setdefault(name, []).append(e["msg"])
    details = "; ".join(
        (f"{name}={inputs[name]!r}: " if name else "")
        + " or ".join(dict.fromkeys(msgs))
        for name, msgs in by_option.items()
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

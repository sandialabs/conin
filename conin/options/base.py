"""The base class of CONIN's method options: validated, and read-tracked."""

from typing import Any

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, PrivateAttr, field_validator

from conin.exceptions import InvalidInputError

from .when import Context, When


class OptionsBugError(RuntimeError):
    """CONIN's code disagrees with its own option table (a bug in CONIN)."""


def opt(default: Any, *, applies: When | None = None, doc: str = "", **kw: Any) -> Any:
    """A field with a default, an optional ``applies`` condition and a description.

    ``kw`` are pydantic's constraints (``ge=1``, ...).  The condition is kept
    in the field's metadata, so a subclass that redefines a field replaces it.
    """
    field = Field(default, description=doc, **kw)
    if applies is not None:
        field.metadata.append(applies)
    return field


class Options(BaseModel):
    """Options of one (task, method); see the subclasses.

    Unknown names raise when the options are built.  Each read of a field
    is recorded; :func:`start` and :func:`finish` compare the options set
    and read with the ``applies`` conditions.
    """

    model_config = ConfigDict(
        extra="forbid", frozen=True, strict=True, arbitrary_types_allowed=True
    )
    _read: set[str] = PrivateAttr(default_factory=set)
    _context: Context | None = PrivateAttr(default=None)

    @field_validator("*", mode="before")
    @classmethod
    def _numpy_scalars(cls, value: Any) -> Any:
        """Take numpy scalars (``np.int64(3)``, ``np.True_``) as Python values.

        The options are strict otherwise: ``"3"`` is not an ``int`` and ``1``
        is not a ``bool`` (an ``int`` is still a ``float``).
        """
        return value.item() if isinstance(value, np.generic) else value

    def __getattribute__(self, name: str) -> Any:
        if name[0] != "_" and name in type(self).model_fields:
            private = object.__getattribute__(self, "__pydantic_private__")
            context = private["_context"]
            if context is not None and not self._applies(name, context):
                raise OptionsBugError(
                    f"conin read option {name!r}, which does not apply here "
                    f"({self._condition(name)}); please report this bug"
                )
            private["_read"].add(name)
        return object.__getattribute__(self, name)

    def get(self, name: str) -> Any:
        """The option ``name`` if it applies to this query, else its default.

        For code shared by queries where an option applies and where it
        does not; reading it records it.
        """
        if self._applies(name, self._context):
            return getattr(self, name)
        return type(self).model_fields[name].default

    def _peek(self, name: str) -> Any:
        """Read ``name`` without recording it (for conditions)."""
        return object.__getattribute__(self, name)

    @classmethod
    def _condition(cls, name: str) -> When | None:
        metadata = cls.model_fields[name].metadata
        return next((m for m in metadata if isinstance(m, When)), None)

    def _applies(self, name: str, context: Context | None) -> bool:
        condition = self._condition(name)
        return condition is None or context is None or condition.holds(self, context)


def start(options: Options, context: Context, what: str) -> None:
    """Check the options a user set against ``context`` and start tracking reads.

    Raises ``InvalidInputError`` for an option set that does not apply.
    """
    for name in sorted(options.model_fields_set):
        if not options._applies(name, context):
            raise InvalidInputError(
                f"Option {name!r} of {what} applies only when "
                f"{options._condition(name)}"
            )
    options._read.clear()
    options._context = context


def finish(options: Options, what: str) -> None:
    """Raise :class:`OptionsBugError` for an applicable option that was never read."""
    missed = [
        name
        for name in type(options).model_fields
        if name not in options._read and options._applies(name, options._context)
    ]
    if missed:
        raise OptionsBugError(
            f"conin did not use the options {missed} of {what}, which apply "
            "here; please report this bug"
        )

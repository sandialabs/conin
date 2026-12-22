"""The options of a class as an RST table, for the docs (``.. options-table::``)."""

import typing

from .base import Options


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

"""Logical combinations (and, or, xor, not, implies) of constraints.

:func:`And`, :func:`Or`, :func:`Xor`, :func:`Not` and :func:`Implies`
combine constraints of one family into a constraint of the same family, so
a combination is accepted by every method that accepts its parts.
Constraints that test assignments (oracle, factor oracle, recursive, MVR)
evaluate their parts; the linear families (pyomo, smoek) switch their parts
on and off with binary variables (see :mod:`conin.constraints.disjunction`),
and toulbar2 constraints take only :func:`And`.

Library constraints (:mod:`conin.constraints.library`) combine into a
:class:`Logic`, a library constraint that takes every family that all of
its parts take.
"""

import warnings
from collections.abc import Callable, Iterable
from typing import Any

from conin.exceptions import InvalidInputError

from .base import Constraint
from .library.base import LibraryConstraint
from .disjunction import pyomo_combination, smoek_combination, smoek_to_pyomo
from .logic_ops import NAMES, OPERATORS, reduce, reduce_partial
from .mvr.constraint import MVRConstraint
from .mvr.operators import mvr_and, mvr_not, mvr_or
from .oracle import FactorOracleConstraint, OracleConstraint
from .oracle.constraint import oracle_accepts
from .recursive import RecursiveConstraint
from .toulbar2 import Toulbar2Constraint


def combination_name(op: str, parts: Iterable[Any]) -> str:
    """``"Or(a, b)"`` and so on, from the parts' names."""
    return f"{NAMES[op]}(" + ", ".join(p.name for p in parts) + ")"


def check_parts(op: str, parts: list[Any]) -> None:
    """Raise ``InvalidInputError`` unless ``parts`` can be combined with ``op``."""
    if op not in OPERATORS:
        raise InvalidInputError(f"Unknown logical operator {op!r}")
    if not parts:
        raise InvalidInputError(f"{NAMES[op]} needs at least one constraint")
    if op == "not" and len(parts) != 1:
        raise InvalidInputError("Not takes exactly one constraint")


def combine(op: str, parts: Iterable[Any], name: str | None = None) -> Any:
    """The constraint ``op`` (``"and"``, ``"or"``, ``"xor"`` or ``"not"``) of ``parts``.

    If all parts are library constraints, the result is a :class:`Logic`,
    another library constraint.  Otherwise the parts must be constraints of
    one family, and the result is of that family; library parts among them
    are written in that family.  Pyomo and smoek parts can be mixed: the
    smoek parts are converted with
    :func:`~conin.constraints.disjunction.smoek_to_pyomo`, and the result is
    a pyomo constraint.

    Raises
    ------
    InvalidInputError
        If the parts mix families, or if their family has no such
        combination (toulbar2 constraints take only ``and``).
    """
    parts = list(parts)
    check_parts(op, parts)
    if all(isinstance(p, LibraryConstraint) for p in parts):
        return Logic(op, parts, name=name)
    for i, p in enumerate(parts):
        if not isinstance(p, (Constraint, LibraryConstraint)):
            raise InvalidInputError(
                f"{NAMES[op]} combines constraints, got {type(p).__name__} "
                f"(argument {i})"
            )
    parts = _write_library_parts(op, parts)
    families = {type(p).family for p in parts}
    if families == {"pyomo", "smoek"}:
        # The smoek parts are written as pyomo constraints.
        parts = [smoek_to_pyomo(p) if p.family == "smoek" else p for p in parts]
        families = {"pyomo"}
    if len(families) > 1:
        raise InvalidInputError(
            f"{NAMES[op]} combines constraints of one family, got the families "
            + ", ".join(sorted(repr(f) for f in families))
        )
    family = families.pop()
    name = name if name is not None else combination_name(op, parts)
    if family not in COMBINERS:
        raise InvalidInputError(
            f"{NAMES[op]} can't combine constraints of the {family!r} family"
        )
    return COMBINERS[family](op, parts, name)


def _write_library_parts(op: str, parts: list[Any]) -> list[Any]:
    """``parts`` with the library constraints written in the other parts' family.

    Library parts mixed with pyomo parts are written as smoek constraints,
    which the pyomo combination converts.
    """
    families = {type(p).family for p in parts if isinstance(p, Constraint)}
    target = "smoek" if families <= {"pyomo", "smoek"} else None
    if target is None and len(families) == 1:
        target = next(iter(families))
    written = []
    for p in parts:
        if isinstance(p, LibraryConstraint):
            if target is None or target not in p.families:
                raise InvalidInputError(
                    f"{NAMES[op]}: the library constraint {p.name} cannot be "
                    "written in the family of the other constraints ("
                    + ", ".join(sorted(repr(f) for f in families))
                    + "); it can be written in "
                    + ", ".join(repr(f) for f in p.families)
                )
            p = p.to(target)
        written.append(p)
    return written


def _oracle(op: str, parts: list[OracleConstraint], name: str) -> OracleConstraint:
    def func(states: dict[Any, Any], data: Any = None) -> bool:
        return reduce(op, (oracle_accepts(c, states, data) for c in parts))

    def partial_func(T: int, states: dict[Any, Any]) -> bool:
        return reduce_partial(op, (c.partial_func(T, states) for c in parts))

    return OracleConstraint(func=func, partial_func=partial_func, name=name)


def _scope(c: FactorOracleConstraint, data: Any) -> list[Any]:
    return list(c.nodes(data)) if callable(c.nodes) else list(c.nodes)


def _factor_oracle(
    op: str, parts: list[FactorOracleConstraint], name: str
) -> FactorOracleConstraint:
    def nodes(data: Any) -> list[Any]:
        scope: dict[Any, None] = {}
        for c in parts:
            scope.update(dict.fromkeys(_scope(c, data)))
        return list(scope)

    def func(states: dict[Any, Any], data: Any) -> bool:
        return reduce(
            op, (c({n: states[n] for n in _scope(c, data)}, data) for c in parts)
        )

    if not any(callable(c.nodes) for c in parts):
        return FactorOracleConstraint(func=func, nodes=nodes(None), name=name)
    return FactorOracleConstraint(func=func, nodes=nodes, name=name)


def _recursive(
    op: str, parts: list[RecursiveConstraint], name: str
) -> RecursiveConstraint:
    # The recursive state is the tuple of the parts' states.
    return RecursiveConstraint(
        initial=lambda x: tuple(c.initial(x) for c in parts),
        update=lambda s, x: tuple(c.update(si, x) for c, si in zip(parts, s)),
        feasible=lambda s: reduce(op, (c.feasible(si) for c, si in zip(parts, s))),
        feasible_partial=lambda s, t, T: reduce_partial(
            op, (c.feasible_partial(si, t, T) for c, si in zip(parts, s))
        ),
        name=name,
    )


def _mvr(op: str, parts: list[MVRConstraint], name: str) -> MVRConstraint:
    def build(hidden_markov_model: Any, data: Any) -> Any:
        mvrs = [c(hidden_markov_model, data) for c in parts]
        with warnings.catch_warnings():
            # mvr_and suggests a list of MVRs instead; here the and is
            # inside another operator, or asked for explicitly.
            warnings.simplefilter("ignore", UserWarning)
            if op == "not":
                return mvr_not(mvrs[0])
            if op == "and":
                return mvr_and(mvrs)
            if op == "or":
                return mvr_or(mvrs)
            # xor: at least one, and no two of them
            pairs = [mvr_and([a, b]) for i, a in enumerate(mvrs) for b in mvrs[i + 1 :]]
            if not pairs:
                return mvrs[0]
            return mvr_and([mvr_or(mvrs), mvr_not(mvr_or(pairs))])

    build.__name__ = name
    return MVRConstraint(func=build, name=name)


def _toulbar2(
    op: str, parts: list[Toulbar2Constraint], name: str
) -> Toulbar2Constraint:
    if op != "and":
        raise InvalidInputError(
            f"{NAMES[op]} can't combine toulbar2 constraints: a toulbar2 cost "
            "function can't be switched off.  Write the parts as smoek "
            "constraints (which the toulbar2 method also takes) to combine them"
        )

    def func(model: Any, data: Any) -> Any:
        for c in parts:
            model = c(model, data)
        return model

    return Toulbar2Constraint(func=func, name=name)


COMBINERS: dict[str, Callable[[str, list[Any], str], Any]] = {
    "oracle": _oracle,
    "factor_oracle": _factor_oracle,
    "recursive": _recursive,
    "mvr": _mvr,
    "toulbar2": _toulbar2,
    "pyomo": pyomo_combination,
    "smoek": smoek_combination,
}


class Logic(LibraryConstraint):
    """The logical ``op`` (``"and"``, ``"or"``, ``"xor"`` or ``"not"``) of ``parts``.

    :func:`And`, :func:`Or`, :func:`Xor`, :func:`Not` and :func:`Implies`
    build it from library constraints.  :meth:`to` writes each part in the
    family and combines them with :func:`combine`, so a combination takes every
    family that all of its parts take.  ``not`` of a constraint with an exact
    negation (``not state_count(s, at_least=k)`` is ``state_count(s,
    at_most=k - 1)``) is written as that negation, which in the linear
    families needs no auxiliary variable.  The oracle forms of ``not``
    cannot prune partial assignments.
    """

    op: str
    parts: tuple[LibraryConstraint, ...]

    def __init__(
        self,
        op: str,
        parts: Iterable[LibraryConstraint],
        *,
        name: str | None = None,
    ) -> None:
        parts = list(parts)
        check_parts(op, parts)
        for p in parts:
            if not isinstance(p, LibraryConstraint):
                raise InvalidInputError(
                    f"Logic combines library constraints, got "
                    f"{type(p).__name__}; use {NAMES[op]} to combine them "
                    "with constraints of a family"
                )
        super().__init__(name if name is not None else combination_name(op, parts))
        self._set(op=op, parts=tuple(parts))

    @property
    def families(self) -> tuple[str, ...]:
        return tuple(
            f
            for f in self.parts[0].families
            if all(f in p.families for p in self.parts)
        )

    def negation(self) -> LibraryConstraint | None:
        if self.op == "not":
            return self.parts[0]
        if self.op == "or" or (self.op == "and" and len(self.parts) == 1):
            negs = [p.negation() for p in self.parts]
            found = [n for n in negs if n is not None]
            if len(found) == len(negs):
                return found[0] if len(found) == 1 else Logic("and", found)
        return None

    def holds(self, xs: Any, T: int | None = None) -> bool:
        """Whether the state sequence ``xs`` satisfies this combination.

        For combinations of sequence constraints (or of combinations of them).
        """
        xs = list(xs)
        parts: tuple[Any, ...] = self.parts
        return reduce(self.op, (p.holds(xs) for p in parts))

    def to(self, family: str) -> Constraint:
        self._check_family(family)
        if self.op == "not":
            negation = self.parts[0].negation()
            if negation is not None:
                return negation.to(family)._replace(name=self.name)
        return combine(self.op, [p.to(family) for p in self.parts], self.name)


def And(*constraints: Any, name: str | None = None) -> Any:
    """All of ``constraints`` hold."""
    return combine("and", constraints, name)


def Or(*constraints: Any, name: str | None = None) -> Any:
    """At least one of ``constraints`` holds."""
    return combine("or", constraints, name)


def Xor(*constraints: Any, name: str | None = None) -> Any:
    """Exactly one of ``constraints`` holds."""
    return combine("xor", constraints, name)


def Not(constraint: Any, *, name: str | None = None) -> Any:
    """``constraint`` does not hold."""
    return combine("not", [constraint], name)


def Implies(condition: Any, consequence: Any, *, name: str | None = None) -> Any:
    """If ``condition`` holds, so does ``consequence`` (``Or(Not(condition), consequence)``)."""
    if name is None:
        name = f"Implies({condition.name}, {consequence.name})"
    return combine("or", [Not(condition), consequence], name)

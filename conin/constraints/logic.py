"""Logical combinations (and, or, xor, not, implies) of constraints of one family.

:func:`all_of`, :func:`any_of`, :func:`exactly_one_of`, :func:`negate` and
:func:`implies` combine constraints of one family into a constraint of the
same family, so a combination is accepted by every method that accepts its
parts.  Constraints that test assignments (oracle, factor oracle, recursive,
MVR) evaluate their parts; the linear families (pyomo, smoek) switch their
parts on and off with binary variables (see :mod:`conin.constraints.disjunction`),
and toulbar2 constraints take only :func:`all_of`.

Library constraints (:mod:`conin.constraints.library`) have their own
combinations, which take every family that all their parts take.
"""

import warnings
from collections.abc import Callable, Iterable
from typing import Any

from conin.exceptions import InvalidInputError

from .base import Constraint
from .disjunction import pyomo_combination, smoek_combination
from .logic_ops import NAMES, OPERATORS, reduce, reduce_partial
from .mvr.constraint import MVRConstraint
from .mvr.operators import mvr_and, mvr_not, mvr_or
from .oracle import FactorOracleConstraint, OracleConstraint
from .oracle.constraint import oracle_accepts
from .recursive import RecursiveConstraint
from .toulbar2 import Toulbar2Constraint


def combination_name(op: str, parts: Iterable[Any]) -> str:
    """``"any_of(a, b)"`` and so on, from the parts' names."""
    return f"{NAMES[op]}(" + ", ".join(p.name for p in parts) + ")"


def check_parts(op: str, parts: list[Any]) -> None:
    """Raise ``InvalidInputError`` unless ``parts`` can be combined with ``op``."""
    if op not in OPERATORS:
        raise InvalidInputError(f"Unknown logical operator {op!r}")
    if not parts:
        raise InvalidInputError(f"{NAMES[op]} needs at least one constraint")
    if op == "not" and len(parts) != 1:
        raise InvalidInputError("negate takes exactly one constraint")


def combine(op: str, parts: Iterable[Any], name: str | None = None) -> Any:
    """The constraint ``op`` (``"and"``, ``"or"``, ``"xor"`` or ``"not"``) of ``parts``.

    The parts must be constraints of one family; the result is of that
    family.

    Raises
    ------
    InvalidInputError
        If the parts mix families, or if their family has no such
        combination (toulbar2 constraints take only ``and``).
    """
    parts = list(parts)
    check_parts(op, parts)
    for i, p in enumerate(parts):
        if not isinstance(p, Constraint):
            raise InvalidInputError(
                f"{NAMES[op]} combines constraints, got {type(p).__name__} "
                f"(argument {i}); library constraints have their own "
                "combinations (conin.constraints.library.any_of, ...)"
            )
    families = {type(p).family for p in parts}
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


def all_of(*constraints: Any, name: str | None = None) -> Any:
    """All of ``constraints`` hold (also ``a & b``)."""
    return combine("and", constraints, name)


def any_of(*constraints: Any, name: str | None = None) -> Any:
    """At least one of ``constraints`` holds (also ``a | b``)."""
    return combine("or", constraints, name)


def exactly_one_of(*constraints: Any, name: str | None = None) -> Any:
    """Exactly one of ``constraints`` holds (also ``a ^ b`` for two)."""
    return combine("xor", constraints, name)


def negate(constraint: Any, *, name: str | None = None) -> Any:
    """``constraint`` does not hold (also ``~a``)."""
    return combine("not", [constraint], name)


def implies(*, condition: Any, consequence: Any, name: str | None = None) -> Any:
    """If ``condition`` holds, so does ``consequence`` (``~condition | consequence``)."""
    if name is None:
        name = f"implies(condition={condition.name}, consequence={consequence.name})"
    return combine("or", [negate(condition), consequence], name)

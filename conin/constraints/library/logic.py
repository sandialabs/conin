"""Logical combinations (and, or, xor, not, implies) of library constraints."""

import warnings
from collections.abc import Iterable
from typing import Any

from conin.constraints.base import Constraint
from conin.constraints.mvr.constraint import MVRConstraint
from conin.constraints.mvr.operators import mvr_and, mvr_not, mvr_or
from conin.constraints.oracle import FactorOracleConstraint, OracleConstraint
from conin.constraints.recursive import RecursiveConstraint
from conin.constraints.smoek import SmoekConstraint
from conin.exceptions import InvalidInputError

from .base import COMBINE, LibraryConstraint

_REDUCERS = {
    "and": all,
    "or": any,
    "xor": lambda values: sum(map(bool, values)) == 1,
    "not": lambda values: not values[0],
}


class Logic(LibraryConstraint):
    """The logical ``op`` (``"and"``, ``"or"``, ``"xor"`` or ``"not"``) of ``parts``.

    The parts are written in the family first and then combined, so a
    combination takes every family that all of its parts take, except:

    - ``"smoek"`` (and so the pyomo and toulbar2 methods) takes ``and``, and
      ``not`` of a constraint with an exact negation (e.g. ``not at_least(s,
      k)`` is ``at_most(s, k - 1)``; ``not`` of an ``or`` of such constraints
      is the ``and`` of their negations).  ``or`` and ``xor`` would need
      auxiliary variables, so they have no smoek form.
    - The oracle forms of ``not`` cannot prune partial assignments.
    """

    def __init__(self, op: str, parts: Iterable[LibraryConstraint]) -> None:
        parts = list(parts)
        if op not in _REDUCERS:
            raise InvalidInputError(f"Unknown logical operator {op!r}")
        if not parts:
            raise InvalidInputError(f"{op} needs at least one constraint")
        for p in parts:
            if not isinstance(p, LibraryConstraint):
                raise InvalidInputError(
                    f"{op} combines library constraints, got {type(p).__name__}; "
                    "combine constraints of one family with the family's own "
                    "operators (e.g. mvr_and) instead"
                )
        if op == "not" and len(parts) != 1:
            raise InvalidInputError("not takes exactly one constraint")
        names = {
            "and": "all_of",
            "or": "any_of",
            "xor": "exactly_one_of",
            "not": "negate",
        }
        super().__init__(f"{names[op]}(" + ", ".join(p.name for p in parts) + ")")
        self.op, self.parts = op, tuple(parts)
        common = [f for f in parts[0].families if all(f in p.families for p in parts)]
        self.families = tuple(f for f in common if f != "smoek" or op == "and")
        if op == "not" and "smoek" not in self.families:
            neg = parts[0].negation()
            if neg is not None and "smoek" in neg.families:
                self.families += ("smoek",)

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
        return self._reduce(p.holds(xs) for p in parts)

    def _reduce(self, values: Iterable[bool]) -> bool:
        return bool(_REDUCERS[self.op](list(values)))

    def _reduce_partial(self, values: Iterable[bool]) -> bool:
        # A prefix can be completed for "and" only if every part's can;
        # for "or"/"xor" if some part's can; "not" can't prune.
        values = list(values)
        if self.op == "and":
            return all(values)
        if self.op == "not":
            return True
        return any(values)

    # The families
    def _parts_in(self, family: str) -> list[Any]:
        return [p.to(family) for p in self.parts]

    def _to_oracle(self) -> Constraint:
        parts = self._parts_in("oracle")

        def func(states: dict[Any, Any]) -> bool:
            return self._reduce(c(states) for c in parts)

        def partial_func(T: int, states: dict[Any, Any]) -> bool:
            return self._reduce_partial(c.partial_func(T, states) for c in parts)

        return OracleConstraint(func=func, partial_func=partial_func, name=self.name)

    def _to_factor_oracle(self) -> Constraint:
        parts = self._parts_in("factor_oracle")

        def nodes(data: Any) -> list[Any]:
            scope: dict[Any, None] = {}
            for c in parts:
                scope.update(
                    dict.fromkeys(c.nodes(data) if callable(c.nodes) else c.nodes)
                )
            return list(scope)

        def func(states: dict[Any, Any], data: Any) -> bool:
            return self._reduce(c(states, data) for c in parts)

        return FactorOracleConstraint(func=func, nodes=nodes, name=self.name)

    def _to_recursive(self) -> Constraint:
        # The recursive state is the tuple of the parts' states.
        parts = self._parts_in("recursive")
        return RecursiveConstraint(
            initial=lambda x: tuple(c.initial(x) for c in parts),
            update=lambda s, x: tuple(c.update(si, x) for c, si in zip(parts, s)),
            feasible=lambda s: self._reduce(c.feasible(si) for c, si in zip(parts, s)),
            feasible_partial=lambda s, t, T: self._reduce_partial(
                c.feasible_partial(si, t, T) for c, si in zip(parts, s)
            ),
            name=self.name,
        )

    def _to_mvr(self) -> Constraint:
        parts = self._parts_in("mvr")

        def build(hidden_markov_model: Any, data: Any) -> Any:
            mvrs = [c(hidden_markov_model, data) for c in parts]
            if self.op == "not":
                return mvr_not(mvrs[0])
            if self.op == "and":
                with warnings.catch_warnings():
                    # mvr_and suggests a list of MVRs instead; here the and
                    # is inside another operator, or asked for explicitly.
                    warnings.simplefilter("ignore", UserWarning)
                    return mvr_and(mvrs)
            if self.op == "or":
                return mvr_or(mvrs)
            # xor: (at least one) and not (two of them)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", UserWarning)
                pairs = [
                    mvr_and([a, b]) for i, a in enumerate(mvrs) for b in mvrs[i + 1 :]
                ]
                if not pairs:
                    return mvrs[0]
                return mvr_and([mvr_or(mvrs), mvr_not(mvr_or(pairs))])

        build.__name__ = self.name
        return MVRConstraint(func=build, name=self.name)

    def _to_smoek(self) -> Constraint:
        if self.op == "not":
            negation = self.parts[0].negation()
            assert negation is not None  # "smoek" is in families only then
            return negation.to("smoek")
        parts = self._parts_in("smoek")

        def func(M: Any, data: Any) -> list[Any]:
            exprs: list[Any] = []
            for c in parts:
                result = c.func(M) if c.num_args == 1 else c.func(M, data)
                exprs.extend(result if isinstance(result, list) else [result])
            return exprs

        func.__name__ = self.name
        return SmoekConstraint(func=func, name=self.name)


def all_of(*constraints: LibraryConstraint) -> Logic:
    """All of ``constraints`` hold (also ``a & b``)."""
    return Logic("and", constraints)


def any_of(*constraints: LibraryConstraint) -> Logic:
    """At least one of ``constraints`` holds (also ``a | b``)."""
    return Logic("or", constraints)


def exactly_one_of(*constraints: LibraryConstraint) -> Logic:
    """Exactly one of ``constraints`` holds (also ``a ^ b`` for two)."""
    return Logic("xor", constraints)


def negate(constraint: LibraryConstraint) -> Logic:
    """``constraint`` does not hold (also ``~a``)."""
    return Logic("not", [constraint])


def implies(*, condition: LibraryConstraint, consequence: LibraryConstraint) -> Logic:
    """If ``condition`` holds, so does ``consequence`` (``~condition | consequence``)."""
    return Logic("or", [negate(condition), consequence])


COMBINE.append(Logic)

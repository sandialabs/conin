"""The base class of the library constraints, and their logical combinations."""

import warnings
from collections.abc import Callable, Iterable
from typing import Any

from conin.constraints.base import Constraint
from conin.constraints.mvr.constraint import MVRConstraint
from conin.constraints.mvr.operators import mvr_and, mvr_not, mvr_or
from conin.constraints.oracle import FactorOracleConstraint, OracleConstraint
from conin.constraints.recursive import RecursiveConstraint
from conin.constraints.smoek import SmoekConstraint
from conin.exceptions import InvalidInputError
from conin.util.frozen import freeze


class LibraryConstraint:
    """A constraint described independently of a constraint family.

    A library constraint says *what* must hold (e.g. "between 10 and 12 h0
    states"); :meth:`to` writes it in a constraint family, so the same
    description can be solved by every method that accepts one of
    :attr:`families`.

    Subclasses override :attr:`families` and implement one ``_to_<family>``
    method per family.
    """

    @property
    def families(self) -> tuple[str, ...]:
        """tuple of str: The families :meth:`to` can write this constraint in."""
        return ()

    def __init__(self, name: str) -> None:
        self._set(name=name)

    def _set(self, **attributes: Any) -> None:
        """Set attributes, as read-only copies; only for ``__init__``."""
        for key, value in attributes.items():
            object.__setattr__(self, key, freeze(value))

    def __setattr__(self, name: str, value: Any) -> None:
        # Library constraints are immutable, like constraints (see
        # architecture.rst, "Immutability").
        raise AttributeError(f"{type(self).__name__} is immutable; cannot set {name!r}")

    name: str

    def to(self, family: str) -> Constraint:
        """This constraint written in ``family``.

        Parameters
        ----------
        family : str
            A constraint family, one of :attr:`families`.

        Returns
        -------
        Constraint
            A constraint of that family (e.g. an
            :class:`~conin.constraints.OracleConstraint` for ``"oracle"``).

        Raises
        ------
        InvalidInputError
            If this constraint cannot be written in ``family``.
        """
        if family not in self.families:
            raise InvalidInputError(
                f"The constraint {self.name} cannot be written in the "
                f"{family!r} family; its families are "
                + ", ".join(repr(f) for f in self.families)
            )
        writer: Callable[[], Constraint] = getattr(self, "_to_" + family)
        return writer()

    def negation(self) -> "LibraryConstraint | None":
        """The library constraint that holds exactly when this one doesn't.

        ``None`` if there is none; :func:`negate` then has no smoek form.
        """
        return None

    def __and__(self, other: "LibraryConstraint") -> "LibraryConstraint":
        return Logic("and", [self, other])

    def __or__(self, other: "LibraryConstraint") -> "LibraryConstraint":
        return Logic("or", [self, other])

    def __xor__(self, other: "LibraryConstraint") -> "LibraryConstraint":
        return Logic("xor", [self, other])

    def __invert__(self) -> "LibraryConstraint":
        return Logic("not", [self])

    def __repr__(self) -> str:
        return f"<{type(self).__name__} {self.name}>"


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

    op: str
    parts: tuple[LibraryConstraint, ...]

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
        self._set(op=op, parts=tuple(parts))

    @property
    def families(self) -> tuple[str, ...]:
        common = [
            f
            for f in self.parts[0].families
            if all(f in p.families for p in self.parts)
        ]
        families = tuple(f for f in common if f != "smoek" or self.op == "and")
        if self.op == "not" and "smoek" not in families:
            negation = self.parts[0].negation()
            if negation is not None and "smoek" in negation.families:
                families += ("smoek",)
        return families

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

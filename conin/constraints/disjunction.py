"""Logical combinations of linear constraints, as Pyomo disjunctions.

A linear constraint can't state "a or b" by itself: each part is put on a
Pyomo :class:`~pyomo.gdp.Disjunct` with a binary indicator, and Pyomo's
big-M transformation (``gdp.bigm``) turns the disjunction into linear
constraints, with big-M constants it computes from the variables' bounds.
The result is an ordinary linear model, so every method that reads the
linear constraints (the integer program, toulbar2) takes it.

``Not`` of a part negates its linear constraints: ``not (lo <= e <= hi)``
is ``e <= lo - 1`` or ``e >= hi + 1``, which needs integer coefficients (the
indicator variables are binary) and a part that declares no variables of
its own.
"""

import functools
import math
from collections.abc import Callable
from typing import Any

from conin.exceptions import InvalidInputError
from conin.util import try_import

from .pyomo import PyomoConstraint
from .smoek import SmoekConstraint
from .smoek.decorators import build_smoek_model

with try_import() as pyomo_available:
    import pyomo.environ as pe
    from pyomo.gdp import Disjunct, Disjunction
    from pyomo.core.expr.visitor import identify_variables
    from pyomo.repn.standard_repn import generate_standard_repn
with try_import() as smoek_available:
    import smoek


class Scope:
    """The model as a constraint function sees it from inside a disjunct.

    Components it adds go on the disjunct; reading an attribute finds the
    disjunct's components first and then the model's (``V``, the index sets
    of the integer program, ...).
    """

    def __init__(self, block: Any, model: Any) -> None:
        object.__setattr__(self, "_block", block)
        object.__setattr__(self, "_model", model)

    def __getattr__(self, name: str) -> Any:
        component = self._block.component(name)
        if component is not None:
            return component
        return getattr(self._model, name)

    def __setattr__(self, name: str, value: Any) -> None:
        setattr(self._block, name, value)

    def component(self, name: str) -> Any:
        found = self._block.component(name)
        return found if found is not None else self._model.component(name)

    def add_component(self, name: str, value: Any) -> None:
        self._block.add_component(name, value)


def _fresh_name(block: Any, base: str) -> str:
    i = 0
    while block.component(f"{base}_{i}") is not None:
        i += 1
    return f"{base}_{i}"


def _integral(expr: Any, name: str) -> tuple[Any, float]:
    """``(linear part, constant)`` of ``expr``; raise unless its coefficients are integers."""
    repn = generate_standard_repn(expr)
    if not repn.is_linear():
        raise InvalidInputError(f"Not needs linear constraints; {name} is not")
    for var, coef in zip(repn.linear_vars, repn.linear_coefs):
        if coef != int(coef) or not (var.is_binary() or var.is_integer()):
            raise InvalidInputError(
                f"Not needs integer coefficients on integer variables; "
                f"{name} has {coef} * {var.name}"
            )
    linear = sum(c * v for v, c in zip(repn.linear_vars, repn.linear_coefs))
    return linear, float(repn.constant or 0)


def negated_sides(block: Any, own_vars: set[int]) -> list[Callable[[Any], None]]:
    """Rules that each add one way of violating the constraints on ``block``.

    ``block``'s constraints hold iff none of the returned alternatives does.
    The constraints are deactivated (the alternatives replace them).

    Raises
    ------
    InvalidInputError
        If a constraint isn't linear with integer coefficients, or uses a
        variable that the part declared itself (``own_vars``: their ids).
    """
    sides: list[Callable[[Any], None]] = []
    for con in list(block.component_data_objects(pe.Constraint, active=True)):
        for var in _vars(con.body):
            if id(var) in own_vars:
                raise InvalidInputError(
                    f"Not can't negate a constraint with its own variables "
                    f"({var.name} in {con.name})"
                )
        body, constant = _integral(con.body, con.name)
        # body is an integer, so not (body <= u) is body >= floor(u) + 1.
        if con.has_ub():
            above = body >= math.floor(float(pe.value(con.upper)) - constant) + 1
            sides.append(functools.partial(_add, expr=above))
        if con.has_lb():
            below = body <= math.ceil(float(pe.value(con.lower)) - constant) - 1
            sides.append(functools.partial(_add, expr=below))
        con.deactivate()
    return sides


def _vars(expr: Any) -> list[Any]:
    return list(identify_variables(expr, include_fixed=False))


def _add(block: Any, *, expr: Any) -> None:
    block.add_component(_fresh_name(block, "negated"), pe.Constraint(expr=expr))


Builder = Callable[[Any, Any], None]
"""``build(block, data)`` adds a basic constraint to ``block`` (the model or
a :class:`Scope` of a disjunct)."""


def _model_of(target: Any) -> Any:
    return target._model if isinstance(target, Scope) else target


def _block_of(target: Any) -> Any:
    return target._block if isinstance(target, Scope) else target


def _tree(constraint: Any, negated: bool = False) -> tuple[Any, ...]:
    """The combination ``constraint`` (negated if ``negated``) as a tree.

    A tree is ``("leaf", constraint, negated)`` or ``(op, [subtrees])`` with
    ``op`` ``"and"``, ``"or"`` or ``"xor"``: negations are pushed down to
    the basic constraints (De Morgan), because a disjunction, with its
    indicator variables, can't be negated.
    """
    if constraint.logic is None:
        return ("leaf", constraint, negated)
    op, parts = constraint.logic
    if op == "not":
        return _tree(parts[0], not negated)
    if not negated:
        return (op, [_tree(p) for p in parts])
    if op == "and":
        return ("or", [_tree(p, True) for p in parts])
    if op == "or":
        return ("and", [_tree(p, True) for p in parts])
    # not xor: none of them, or two of them
    pairs = [
        ("and", [_tree(a), _tree(b)])
        for i, a in enumerate(parts)
        for b in parts[i + 1 :]
    ]
    none = ("and", [_tree(p, True) for p in parts])
    return ("or", [none] + pairs)


def _build_on(
    tree: tuple[Any, ...], model: Any, data: Any, leaf: Callable, block: Any
) -> None:
    build_tree(tree, Scope(block, model), data, leaf)


def build_tree(tree: tuple[Any, ...], target: Any, data: Any, leaf: Callable) -> None:
    """Add the constraints of ``tree`` to ``target``.

    ``leaf(constraint, target, data)`` adds a basic constraint.
    """
    model, block = _model_of(target), _block_of(target)
    if tree[0] == "leaf":
        _, constraint, negated = tree
        if not negated:
            leaf(constraint, target, data)
            return
        part = Disjunct()
        block.add_component(_fresh_name(block, "negated_part"), part)
        leaf(constraint, Scope(part, model), data)
        own = {id(v) for v in part.component_data_objects(pe.Var)}
        sides = negated_sides(part, own)
        part.deactivate()
        if not sides:  # a part without constraints always holds
            block.add_component(
                _fresh_name(block, "negated"),
                pe.Constraint(rule=pe.Constraint.Infeasible),
            )
            return
        _disjunction(block, model, sides, exactly_one=False)
        return
    op, subtrees = tree
    if op == "and":
        # Each part on a block of its own, so that their component names
        # can't collide.
        for sub in subtrees:
            b = pe.Block()
            block.add_component(_fresh_name(block, "part"), b)
            build_tree(sub, Scope(b, model), data, leaf)
        return
    _disjunction(
        block,
        model,
        [functools.partial(_build_on, s, model, data, leaf) for s in subtrees],
        exactly_one=op == "xor",
    )


def _disjunction(
    block: Any, model: Any, sides: list[Callable[[Any], None]], *, exactly_one: bool
) -> None:
    """At least (or exactly) one of ``sides`` holds, as linear constraints on ``block``."""
    name = _fresh_name(block, "disjunction")
    disjuncts = Disjunct(range(len(sides)))
    block.add_component(name + "_parts", disjuncts)
    for i, side in enumerate(sides):
        side(disjuncts[i])
    disjunction = Disjunction(
        expr=[disjuncts[i] for i in range(len(sides))], xor=exactly_one
    )
    block.add_component(name, disjunction)
    pe.TransformationFactory("gdp.bigm").apply_to(model, targets=[disjunction])


def _pyomo_leaf(constraint: PyomoConstraint, target: Any, data: Any) -> None:
    constraint(target, data)


def pyomo_combination(
    op: str, parts: list[PyomoConstraint], name: str
) -> PyomoConstraint:
    """The pyomo constraint ``op`` of ``parts`` (see :mod:`conin.constraints.logic`)."""
    logic = (op, tuple(parts))

    def func(model: Any, data: Any) -> None:
        tree = _tree(_Combination(logic))
        build_tree(tree, model, data, _pyomo_leaf)

    func.__name__ = name
    return PyomoConstraint(func=func, name=name, logic=logic)


class _Combination:
    """A stand-in with only ``logic``, for :func:`_tree` (the root)."""

    def __init__(self, logic: tuple[str, tuple[Any, ...]]) -> None:
        self.logic = logic


def smoek_combination(
    op: str, parts: list[SmoekConstraint], name: str
) -> SmoekConstraint:
    """The smoek constraint ``op`` of ``parts`` (see :mod:`conin.constraints.logic`).

    Its function adds nothing to the smoek model; the translations read its
    ``logic`` attribute, ``(op, parts)``, instead (see
    :func:`add_smoek_to_pyomo_block`).
    """

    def func(model: Any, data: Any) -> None:
        return None

    func.__name__ = name
    return SmoekConstraint(func=func, name=name, logic=(op, tuple(parts)))


def _smoek_leaf(constraint: SmoekConstraint, target: Any, data: Any) -> None:
    add_smoek_to_pyomo_block([constraint], _block_of(target), _model_of(target), data)


def add_smoek_to_pyomo_block(
    constraints: list[SmoekConstraint], block: Any, model: Any, data: Any
) -> None:
    """Generate smoek ``constraints`` as Pyomo components on ``block``.

    ``model.V`` maps ``V(...)`` to the Pyomo variables.  The plain smoek
    constraints are generated together on ``block``; each combination puts
    its parts on disjuncts (see :func:`build_tree`).
    """
    plain = [c for c in constraints if c.logic is None]
    if plain:
        block.V = model.V
        smoek.pymodel.pyomo.generate(
            model=build_smoek_model(plain, data),
            pyomo_model=block,
            data=data,
            component_map=dict(V=model.V),
        )
    for c in constraints:
        if c.logic is not None:
            sub = pe.Block()
            block.add_component(_fresh_name(block, "combination"), sub)
            build_tree(_tree(c), Scope(sub, model), data, _smoek_leaf)


def smoek_to_pyomo(constraint: SmoekConstraint) -> PyomoConstraint:
    """The smoek ``constraint`` as a pyomo constraint.

    The pyomo constraint generates the smoek constraint's Pyomo components
    (as the integer program would) on a block of its own, so it can be
    combined with other pyomo constraints (see :mod:`conin.constraints.logic`).
    Combinations of smoek constraints convert too.

    Raises
    ------
    InvalidInputError
        If ``constraint`` is not a :class:`SmoekConstraint`.
    """
    if not isinstance(constraint, SmoekConstraint):
        raise InvalidInputError(
            f"smoek_to_pyomo takes a smoek constraint, got {type(constraint).__name__}"
        )

    def func(model: Any, data: Any) -> None:
        if not smoek_available:
            build_smoek_model([constraint], data)  # raises the ImportError
        block, owner = _block_of(model), _model_of(model)
        sub = pe.Block()
        block.add_component(_fresh_name(block, "smoek"), sub)
        add_smoek_to_pyomo_block([constraint], sub, owner, data)

    func.__name__ = constraint.name
    return PyomoConstraint(func=func, name=constraint.name)

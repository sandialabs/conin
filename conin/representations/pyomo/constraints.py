"""Constraint application for the Pyomo-backend representations.

* :func:`apply_pyomo_constraints`: the single constraint applier for the
  ``"pyomo"`` and ``"pyomo_network_flow"`` representations, covering the
  ``"pyomo"`` and ``"smoek"`` constraint families;
* :func:`add_smoek_constraints_to_pyomo_model`: the smoek->Pyomo translation.
"""

from collections.abc import Iterable, Mapping, Sequence
from typing import Any

import pyomo.environ as pe

from conin.constraints.base import Constraint
from conin.constraints.disjunction import add_smoek_to_pyomo_block, smoek_available
from conin.constraints.smoek.decorators import SmoekConstraint, build_smoek_model
from conin.exceptions import InvalidInputError
from conin.representations.base import apply_constraints


def add_smoek_constraints_to_pyomo_model(
    *, pgm: Any, constraints: Sequence[SmoekConstraint], model: Any, data: Any
) -> Any:
    """Translate smoek constraints into Pyomo components on ``model``.

    The components go on a block, ``model.smoek_constraints``, so that the
    names the smoek constraints choose (``o``, ``c1``, ``y``, ...) cannot
    replace the components of CONIN's integer program.  ``model.V`` must be
    the :class:`PyomoVarWrapper` of the model.  ``pgm`` is unused (kept for
    symmetry with the other backends).

    Raises
    ------
    ImportError
        If smoek is not installed.
    InvalidInputError
        If ``model`` already has a component ``smoek_constraints``.
    """
    if model.component("smoek_constraints") is not None:
        raise InvalidInputError(
            "The integer program already has a component smoek_constraints "
            "(added by a pyomo constraint?); CONIN puts the smoek constraints "
            "there, so give that component another name"
        )
    if not smoek_available:
        build_smoek_model(constraints, data)  # raises the ImportError
    model.smoek_constraints = pe.Block()
    add_smoek_to_pyomo_block(list(constraints), model.smoek_constraints, model, data)
    return model


def _apply_pyomo_family(constraints: Iterable[Any], model: Any, data: Any) -> Any:
    for func in constraints:
        before = {c.local_name: c for c in model.component_objects(descend_into=False)}
        result = func(model, data)
        if result is model:
            _reject_replaced_components(before, model, func.name)
        model = result
    return model


def _reject_replaced_components(
    before: Mapping[str, Any], model: Any, constraint_name: str
) -> None:
    """Raise if a constraint function replaced components of ``model``.

    Pyomo replaces a component that is assigned to an existing name with
    only a warning, so a constraint that reuses a name (e.g. two constraints
    that both set ``model.change``, or one that sets CONIN's ``model.q``)
    would silently drop the earlier component from the integer program.
    """
    replaced = sorted(
        name
        for name, comp in before.items()
        if model.component(name) is not None and model.component(name) is not comp
    )
    if replaced:
        raise InvalidInputError(
            f"Pyomo constraint {constraint_name!r} replaced the components "
            f"{replaced} of the integer program, which were added by CONIN or "
            f"by an earlier constraint; give its components other names"
        )


def apply_pyomo_constraints(
    *, pgm: Any, constraints: Iterable[Constraint], model: Any, data: Any
) -> Any:
    """Apply constraints of a Pyomo-backend family to a Pyomo ``model``.

    This is the single constraint applier for the ``"pyomo"`` and
    ``"pyomo_network_flow"`` representations.

    Parameters
    ----------
    pgm : GraphicalModel
        The (possibly unrolled) model the formulation was built from.
    constraints : sequence of PyomoConstraint or SmoekConstraint
        Constraints of the ``"pyomo"`` and ``"smoek"`` families.
    model : pyomo.environ.ConcreteModel
        The model; constraint functions see ``model.V(...)``.
    data : object
        Passed to each constraint function.

    Returns
    -------
    pyomo.environ.ConcreteModel

    Raises
    ------
    TypeError
        For constraints of another family.
    InvalidInputError
        If a pyomo constraint replaces a component of ``model`` (one of
        CONIN's or one added by an earlier constraint) by assigning to its
        name.
    """
    return apply_constraints(
        constraints,
        {
            "pyomo": lambda cons, m: _apply_pyomo_family(cons, m, data),
            "smoek": lambda cons, m: add_smoek_constraints_to_pyomo_model(
                pgm=pgm, constraints=cons, model=m, data=data
            ),
        },
        model,
        backend="pyomo",
    )

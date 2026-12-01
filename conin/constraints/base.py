import copy
from abc import ABC
from collections.abc import Callable, Iterable
from typing import Any, ClassVar, NoReturn, TypeVar

from conin.util.frozen import freeze

C = TypeVar("C")
# The class of a constraint (typing.Self needs Python 3.11).
S = TypeVar("S", bound="Constraint")


class Constraint(ABC):
    """
    Abstract base class for all conin constraints.

    A constraint is a plain container.  Concrete subclasses hold the user
    function (``func``), a human-readable ``name``, the number of arguments
    accepted by ``func`` (``num_args``) and any class-specific metadata.
    Applying a constraint to a model is the job of the inference and
    representation code, not of the constraint itself.

    Constraints are immutable, like the models and the constrained models:
    assigning or deleting an attribute raises ``AttributeError``, and lists
    and dicts are stored as read-only copies (:func:`conin.util.frozen.freeze`).
    Subclasses set their attributes in ``__init__`` with :meth:`_set`, and
    derive changed constraints with :meth:`_replace`.
    """

    family: ClassVar[str | None] = None
    """str or None: The constraint family.

    The family decides which representations can apply the constraint, so
    the methods that a constrained model supports are those whose
    representation accepts all of its families.  Most constraint classes
    form their own family (e.g. ``"pyomo"``,
    ``"toulbar2"``, ``"oracle"``).  Concrete subclasses must override this;
    the base class value is ``None``.
    """

    def _set(self, **attributes: Any) -> None:
        """Set attributes, as read-only copies; only for ``__init__`` and :meth:`_replace`."""
        for name, value in attributes.items():
            object.__setattr__(self, name, freeze(value))

    def _replace(self: S, **attributes: Any) -> S:
        """Return a shallow copy of this constraint with other ``attributes``."""
        result = copy.copy(self)
        result._set(**attributes)
        return result

    def __setattr__(self, name: str, value: Any) -> NoReturn:
        raise AttributeError(f"{type(self).__name__} is immutable; cannot set {name!r}")

    def __delattr__(self, name: str) -> NoReturn:
        raise AttributeError(
            f"{type(self).__name__} is immutable; cannot delete {name!r}"
        )


def constraint_families(constraints: Iterable[Constraint]) -> set[str | None]:
    """The set of distinct families of ``constraints``."""
    return {type(c).family for c in constraints}


def group_by_family(
    constraints: Iterable[Constraint],
) -> dict[str | None, tuple[Constraint, ...]]:
    """``{family: tuple of constraints}``, in the order the families first appear."""
    groups: dict[str | None, list[Constraint]] = {}
    for c in constraints:
        groups.setdefault(type(c).family, []).append(c)
    return {family: tuple(cons) for family, cons in groups.items()}


def decorate(
    func: Callable[..., Any] | None,
    decorator: Callable[[Callable[..., Any]], C],
    decorator_name: str,
) -> C | Callable[[Callable[..., Any]], C]:
    """``decorator(func)``, or ``decorator`` itself if ``func`` is ``None``.

    The ``*_constraint_fn`` decorators use it so that they work both as
    ``@name`` and ``@name(...)``.

    Raises
    ------
    TypeError
        If ``func`` is given but is not callable (e.g. an option passed by
        position instead of by keyword).
    """
    if func is None:
        return decorator
    if not callable(func):
        raise TypeError(
            f"{decorator_name}() takes its options as keyword arguments, "
            f"got {func!r} by position."
        )
    return decorator(func)

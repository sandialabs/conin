"""The constrained graphical model: a graphical model paired with constraints."""

from collections.abc import Iterable
from typing import Any, cast

from conin.constraints.base import Constraint, constraint_families
from conin.constraints.library.base import FAMILY_PREFERENCE, LibraryConstraint
from conin.exceptions import InvalidInputError
from conin.graphical_models.base import GraphicalModel, set_constrained_class
from conin.representations.base import (
    build_representation,
    combinable_families,
    get_representation_builder,
    registered_model_type,
    representation_kinds,
    supported_representations,
)

AnyConstraint = Constraint | LibraryConstraint
"""A constraint of a family, or a library constraint (family ``"library"``)."""


def pgmpy_hint(model: object) -> str:
    """A hint for the ``TypeError`` of a pgmpy model (empty for other objects)."""
    if type(model).__module__.split(".")[0] == "pgmpy":
        return (
            " pgmpy models are not accepted: convert them with "
            "conin.util.pgmpy.convert_pgmpy_to_conin."
        )
    return ""


class ConstrainedGraphicalModel:
    """An immutable graphical model paired with an immutable tuple of constraints.

    The same class wraps every kind of model (Markov network, Bayesian
    network, dynamic Bayesian network, hidden Markov model); what a
    constrained model supports follows from :attr:`model_type`.

    Parameters
    ----------
    model : GraphicalModel
        The unconstrained model. Some representation builder must be
        registered for its class or one of its base classes (see
        :attr:`model_type`).
    constraints : Constraint or iterable of Constraint, optional
        The constraints: a single constraint, or a list, tuple or other
        iterable of constraints. Each family (``type(c).family``) must be
        supported for :attr:`model_type`: some representation builder must
        be registered for it (see
        :func:`conin.representations.supported_representations`). Constraints
        of several families can be combined if one representation accepts
        all of them, e.g. ``"smoek"`` with ``"pyomo"`` for the integer
        program. ``None`` is treated as no constraints. Library constraints
        (:mod:`conin.constraints.library`, family ``"library"``) can be given
        as they are: each representation writes them in a family it accepts
        (see :meth:`representation`).
    data : object, optional
        Application data passed to the representation builders (e.g. to MVR
        factories or Pyomo constraint functions).

    Notes
    -----
    Instances are immutable: assigning or deleting attributes raises
    ``AttributeError``. Use :meth:`with_constraints` or :meth:`with_model` to
    derive a new object.

    Representations are built by :meth:`representation` on every call (they
    are not cached).

    The queries and ``model.representation(kind)`` wrap bare models in this
    class with no constraints.
    """

    __slots__ = ("_model", "_model_type", "_constraints", "_families", "_data")

    _model: GraphicalModel
    _model_type: type
    _constraints: tuple[AnyConstraint, ...]
    _families: tuple[str, ...]
    _data: Any

    def __init__(
        self,
        model: GraphicalModel,
        constraints: AnyConstraint | Iterable[AnyConstraint] | None = (),
        *,
        data: Any = None,
    ) -> None:
        if not isinstance(model, GraphicalModel):
            raise TypeError(
                f"{type(self).__name__} expects a conin graphical model, got "
                f"{type(model).__name__}.{pgmpy_hint(model)}"
            )
        model_type = registered_model_type(type(model))
        if model_type is None:
            raise TypeError(
                f"{type(self).__name__}: no representations are registered for "
                f"{type(model).__name__} or its base classes"
            )
        object.__setattr__(self, "_model", model)
        object.__setattr__(self, "_model_type", model_type)

        constraints = self._normalise_constraints(constraints)
        families = self._derive_families(constraints)
        object.__setattr__(self, "_constraints", constraints)
        object.__setattr__(self, "_families", families)
        object.__setattr__(self, "_data", data)

    # ------------------------------------------------------------------
    # Validation
    # ------------------------------------------------------------------

    def _normalise_constraints(
        self, constraints: AnyConstraint | Iterable[AnyConstraint] | None
    ) -> tuple[AnyConstraint, ...]:
        if constraints is None:
            return ()
        if isinstance(constraints, (Constraint, LibraryConstraint)):
            return (constraints,)
        if isinstance(constraints, (str, bytes)):
            raise InvalidInputError(
                f"{type(self).__name__}: constraints must be an iterable of "
                f"Constraint objects, got {type(constraints).__name__}"
            )
        try:
            constraints = tuple(constraints)
        except TypeError:
            raise InvalidInputError(
                f"{type(self).__name__}: constraints must be an iterable of "
                f"Constraint objects, got {type(constraints).__name__}"
            ) from None
        for i, c in enumerate(constraints):
            if not isinstance(c, (Constraint, LibraryConstraint)):
                raise InvalidInputError(
                    f"{type(self).__name__}: constraint {i} is not a "
                    f"conin.constraints.Constraint: {type(c).__name__}"
                )
        return constraints

    def _derive_families(
        self, constraints: tuple[AnyConstraint, ...]
    ) -> tuple[str, ...]:
        families = tuple(sorted(constraint_families(constraints), key=str))
        if "library" in families:
            self._check_library_constraints(constraints)
            return cast(tuple[str, ...], families)
        # A family is accepted iff some representation builder is registered
        # for (model_type, family), and several families iff one builder is
        # registered for all of them: the registry is the single record of
        # what is supported.
        supported = self._supported_families()
        for family in families:
            if family not in supported:
                raise InvalidInputError(
                    f"{type(self).__name__} does not support constraint family "
                    f"{family!r}; supported families: {supported}"
                )
        # Every family is supported, so none is None.
        checked = cast(tuple[str, ...], families)
        if len(checked) > 1 and not representation_kinds(self._model_type, checked):
            combinable = "; ".join(
                f"{kind!r}: {list(fams)}"
                for kind, fams in combinable_families(self._model_type).items()
            )
            raise InvalidInputError(
                f"{type(self).__name__}: no representation of "
                f"{self._model_type.__name__} accepts the constraint families "
                f"{list(families)} together. Families that can be combined: "
                f"{combinable or 'none'}."
            )
        return checked

    def _check_library_constraints(
        self, constraints: tuple[AnyConstraint, ...]
    ) -> None:
        """Check that some representation can apply all of ``constraints``."""
        kinds = sorted({k for k, _ in supported_representations(self._model_type)})
        if not any(_written_for(kind, self._model_type, constraints) for kind in kinds):
            library = [c.name for c in constraints if isinstance(c, LibraryConstraint)]
            others = sorted({str(type(c).family) for c in constraints} - {"library"})
            raise InvalidInputError(
                f"{type(self).__name__}: no representation of "
                f"{self._model_type.__name__} accepts the library constraints "
                f"{library}"
                + (
                    f" together with constraints of the families {others}"
                    if others
                    else ""
                )
                + ". The .families of a library constraint lists the families "
                "it can be written in."
            )

    def _supported_families(self) -> list[str]:
        """The sorted families of the builders registered for ``model_type``."""
        return sorted(
            {f for _, f in supported_representations(self._model_type) if f is not None}
        )

    # ------------------------------------------------------------------
    # Read-only properties
    # ------------------------------------------------------------------

    @property
    def model(self) -> GraphicalModel:
        """The wrapped unconstrained graphical model."""
        return self._model

    @property
    def model_type(self) -> type:
        """type: The model class the representations are registered under.

        The nearest class in ``type(model).__mro__`` that has a registered
        representation builder, e.g. ``HiddenMarkovModel`` for a subclass of
        it.
        """
        return self._model_type

    @property
    def nodes(self) -> list[Any]:
        """The underlying model's nodes (models that have nodes only)."""
        return self._model.nodes  # type: ignore[attr-defined]

    def states_of(self, node: Any) -> list[Any]:
        """Return the allowed states for ``node`` in the underlying model."""
        return self._model.states_of(node)  # type: ignore[attr-defined]

    @property
    def constraints(self) -> tuple[AnyConstraint, ...]:
        """tuple of Constraint: The constraints (possibly empty).

        Library constraints are kept as they were given (see
        :meth:`written_constraints`).
        """
        return self._constraints

    @property
    def constraint_family(self) -> str | None:
        """str or None: The family shared by all constraints.

        ``None`` if there are no constraints or they belong to several
        families (see :attr:`constraint_families`).
        """
        return self._families[0] if len(self._families) == 1 else None

    @property
    def constraint_families(self) -> tuple[str, ...]:
        """tuple of str: The sorted families of the constraints (empty if there are none)."""
        return self._families

    @property
    def data(self) -> Any:
        """The application data passed to the representation builders (or ``None``)."""
        return self._data

    # ------------------------------------------------------------------
    # Representations
    # ------------------------------------------------------------------

    def representation(self, kind: str, **structure_params: Any) -> Any:
        """Build the ``kind`` representation of this model.

        Calls ``builder(self, **structure_params)``. A new representation is
        built on every call; nothing is cached, so the caller owns the result.

        Library constraints are first written in the first family of
        :data:`~conin.constraints.library.base.FAMILY_PREFERENCE` that they
        take and that the ``kind`` builder accepts together with the other
        constraints; the builder sees the written constraints.

        Raises
        ------
        InvalidInputError
            If no builder is registered for ``kind``, :attr:`model_type` and
            all of :attr:`constraint_families`. The message lists the
            supported pairs.
        """
        if "library" in self._families:
            constraints = _written_for(kind, self._model_type, self._constraints)
            others = [f for f in self._families if f != "library"]
            if constraints is None and not all(
                get_representation_builder(kind, self._model_type, f) for f in others
            ):
                # The constraints of a family are the problem; the registry's
                # message names them.
                cmodel = type(self)(
                    self._model,
                    [c for c in self._constraints if type(c).family != "library"],
                    data=self._data,
                )
                return build_representation(cmodel, kind, **structure_params)
            if constraints is None:
                library = [
                    f"{c.name} ({', '.join(c.families)})"
                    for c in self._constraints
                    if isinstance(c, LibraryConstraint)
                ]
                supported = ", ".join(
                    f"({k!r}, {f!r})"
                    for k, f in supported_representations(self._model_type)
                    if k == kind
                )
                raise InvalidInputError(
                    f"No {kind!r} representation of "
                    f"{self._model_type.__name__} accepts these constraints: "
                    f"the library constraints {library} (with the families "
                    "they can be written in) cannot all be written in a "
                    f"family that it accepts. It accepts: {supported or 'none'}."
                )
            cmodel = type(self)(self._model, constraints, data=self._data)
            return build_representation(cmodel, kind, **structure_params)
        return build_representation(self, kind, **structure_params)

    def written_constraints(self, family: str) -> tuple[Constraint, ...]:
        """The constraints, with the library constraints written in ``family``.

        For code that needs constraints of a family it knows (e.g. the
        feasibility checks); other constraints are returned as they are.

        Raises
        ------
        InvalidInputError
            If a library constraint can't be written in ``family``.
        """
        return tuple(
            c.to(family) if isinstance(c, LibraryConstraint) else c
            for c in self._constraints
        )

    @classmethod
    def ensure(
        cls,
        model: "GraphicalModel | ConstrainedGraphicalModel",
        model_type: type | None = None,
    ) -> "ConstrainedGraphicalModel":
        """Return ``model`` as a constrained model.

        A constrained model is returned as it is, and a bare model is wrapped
        with no constraints.  Lets functions that accept either a bare or a
        constrained model work on the constrained one.

        Parameters
        ----------
        model : GraphicalModel or ConstrainedGraphicalModel
            The model.
        model_type : type, optional
            If given, the (wrapped) model must be an instance of it, e.g.
            ``HiddenMarkovModel`` for the HMM-only algorithms.

        Raises
        ------
        TypeError
            If ``model`` is not a supported model, or not a ``model_type``.
        """
        # cls() raises TypeError for a model of another constrained class.
        cmodel = model if isinstance(model, cls) else cls(model)  # type: ignore[arg-type]
        if model_type is not None and not isinstance(cmodel.model, model_type):
            raise TypeError(
                f"Expected a {model_type.__name__} or a constrained "
                f"{model_type.__name__}, got {_describe(model)}"
            )
        return cmodel

    def with_constraints(
        self, constraints: AnyConstraint | Iterable[AnyConstraint] | None
    ) -> "ConstrainedGraphicalModel":
        """Return a new object with the same model and data and new constraints.

        ``constraints`` is a single constraint or an iterable of constraints,
        as in the constructor.
        """
        return type(self)(self._model, constraints, data=self._data)

    def with_model(self, model: GraphicalModel) -> "ConstrainedGraphicalModel":
        """Return a new object with the same constraints and data and a new model."""
        return type(self)(model, self._constraints, data=self._data)

    # ------------------------------------------------------------------
    # Immutability, copying and pickling
    # ------------------------------------------------------------------

    def __setattr__(self, name: str, value: Any) -> None:
        raise AttributeError(
            f"{type(self).__name__} is immutable; cannot set {name!r}. "
            "Use with_constraints() or with_model() to derive a new object."
        )

    def __delattr__(self, name: str) -> None:
        raise AttributeError(
            f"{type(self).__name__} is immutable; cannot delete {name!r}"
        )

    def __getstate__(self) -> tuple[Any, ...]:
        return (
            self._model,
            self._model_type,
            self._constraints,
            self._families,
            self._data,
        )

    def __setstate__(self, state: tuple[Any, ...]) -> None:
        model, model_type, constraints, families, data = state
        object.__setattr__(self, "_model", model)
        object.__setattr__(self, "_model_type", model_type)
        object.__setattr__(self, "_constraints", constraints)
        object.__setattr__(self, "_families", families)
        object.__setattr__(self, "_data", data)

    def __repr__(self) -> str:
        names = [getattr(c, "name", type(c).__name__) for c in self._constraints]
        return (
            f"{type(self).__name__}(model={type(self._model).__name__}, "
            f"constraint_families={list(self._families)!r}, constraints={names!r})"
        )


def _written_for(
    kind: str, model_type: type, constraints: tuple[Any, ...]
) -> tuple[Constraint, ...] | None:
    """``constraints`` with the library ones written for one ``kind`` builder.

    Each library constraint is written in the first family of
    ``FAMILY_PREFERENCE`` that it takes and that the builder of the other
    constraints accepts.  ``None`` if no builder of ``kind`` accepts them all.
    """
    library = [c for c in constraints if isinstance(c, LibraryConstraint)]
    others = {type(c).family for c in constraints} - {"library"}
    builders = {get_representation_builder(kind, model_type, f) for f in others}
    if None in builders or len(builders) > 1:
        return None
    builder = builders.pop() if builders else None

    def accepted(family: str) -> bool:
        b = get_representation_builder(kind, model_type, family)
        return b is not None and (builder is None or b is builder)

    chosen = {}
    for c in library:
        family = next(
            (f for f in FAMILY_PREFERENCE if f in c.families and accepted(f)), None
        )
        if family is None:
            return None
        chosen[id(c)] = family
    # Library constraints written in different families must share a builder.
    written = {get_representation_builder(kind, model_type, f) for f in chosen.values()}
    if builder is None and len(written) > 1:
        return None
    return tuple(
        c.to(chosen[id(c)]) if isinstance(c, LibraryConstraint) else c
        for c in constraints
    )


def _describe(model: object) -> str:
    """``HiddenMarkovModel`` or ``ConstrainedGraphicalModel(HiddenMarkovModel)``."""
    if isinstance(model, ConstrainedGraphicalModel):
        return f"{type(model).__name__}({type(model.model).__name__})"
    return type(model).__name__


set_constrained_class(ConstrainedGraphicalModel)

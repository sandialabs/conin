import inspect
from collections.abc import Callable, Iterable
from typing import Any

from conin.constraints.base import Constraint
from conin.exceptions import InvalidInputError


class FactorOracleConstraint(Constraint):
    """
    A predicate with an explicit node scope.

    A factor oracle constraint is materialised into an indicator factor by
    enumerating every assignment over its ``nodes`` (see
    :func:`conin.representations.variable_elimination.materialise_factor_oracle`).
    This is how oracle constraints are used with variable elimination.

    Parameters
    ----------
    func : callable
        The constraint predicate ``func(assignment) -> bool``, or
        ``func(assignment, data) -> bool`` for constraints that need
        inference-time data.  ``assignment`` is a dict mapping node names to
        states.
    nodes : list or callable
        Node scope: a list of node names (stored as a read-only list), or a
        callable ``nodes(data)`` that yields node names.
    name : str, optional
        Human-readable name.  Defaults to ``func.__name__``.

    Raises
    ------
    InvalidInputError
        If ``nodes`` is ``None``.
    """

    family = "factor_oracle"

    func: Callable[..., Any]
    nodes: list[Any] | Callable[[Any], Iterable[Any]]
    num_args: int
    name: str

    def __init__(
        self,
        *,
        func: Callable[..., Any],
        nodes: Iterable[Any] | Callable[[Any], Iterable[Any]],
        name: str | None = None,
    ) -> None:
        if nodes is None:
            raise InvalidInputError(
                "FactorOracleConstraint requires a nodes scope (a list or a callable)."
            )
        self._set(
            func=func,
            nodes=nodes if callable(nodes) else list(nodes),
            num_args=len(inspect.signature(func).parameters),
            name=name if name is not None else func.__name__,
        )

    def __call__(self, assignment: dict[Any, Any], data: Any = None) -> bool:
        """
        Evaluate the predicate on ``assignment``.

        Parameters
        ----------
        assignment : dict
            Mapping from node names to states.
        data : optional
            Inference-time data, passed to ``func`` when it takes two
            arguments.

        Returns
        -------
        bool
        """
        if self.num_args == 1:
            return self.func(assignment)
        return self.func(assignment, data)

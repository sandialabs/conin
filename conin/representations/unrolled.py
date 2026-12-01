"""Time ranges of the representations of unrolled DBNs and HMMs.

The ``"pyomo"``, ``"toulbar2"`` and ``"variable_elimination"`` representations
of a DBN or an HMM are built on the model unrolled over ``start..stop``
(``start`` and ``stop`` are structure parameters).  This module holds what they share:

* :class:`UnrolledDBNMixin` and :class:`UnrolledHMMMixin`: the ``start``,
  ``stop`` (and ``hidden_to_internal``) attributes, :attr:`time_steps` and the
  fields these add to the constraint ``data`` (:meth:`structure_fields`);
* :func:`dbn_time_range` and :func:`hmm_time_range`: the default ``stop`` of
  a DBN and the check that an HMM has one;
* :func:`last_time`: the latest time of the nodes a query names, which the
  queries use as the default ``stop``;
* :func:`unrolled_evidence` and :class:`ObservationsEvidenceMixin`: the
  observations of an HMM as the evidence ``{("E", t): label}`` of its
  unrolled DBN.
"""

import numbers
from collections.abc import Iterable, Mapping, Sequence
from typing import Any, cast

import munch

from conin.exceptions import InvalidInputError
from conin.util.constraint_data import dbn_time_fields, hmm_time_fields

DEFAULT_DBN_STOP = 1
"""int: The ``stop`` of a DBN representation built without one."""


def dbn_time_range(start: int, stop: int | None) -> tuple[int, int]:
    """Return ``(start, stop)`` of a DBN representation (``stop=None`` means 1)."""
    return start, DEFAULT_DBN_STOP if stop is None else stop


def last_time(nodes: Iterable[Any]) -> int | None:
    """The largest time ``t`` of the time-indexed nodes ``(name, t)`` in ``nodes``.

    ``None`` if no node is time-indexed.
    """
    times = [
        node[1]
        for node in nodes
        if isinstance(node, tuple)
        and len(node) == 2
        and isinstance(node[1], numbers.Integral)
    ]
    # NumPy integers count as times too.
    return cast(int | None, max(times, default=None))


def hmm_time_range(start: int, stop: int | None) -> tuple[int, int]:
    """Return ``(start, stop)`` of an HMM representation.

    Raises
    ------
    InvalidInputError
        If ``stop`` is ``None``: the last time step of an HMM is that of the
        last observation, so it has no default here.
    """
    if stop is None:
        raise InvalidInputError(
            "The HMM representation needs a stop time (the last observation)"
        )
    return start, stop


class UnrolledDBNMixin:
    """A representation of a DBN unrolled over ``start..stop``.

    Put it before the backend base class (``class
    PyomoDBNRepresentation(UnrolledDBNMixin, PyomoFactorRepresentation)``):
    it sets ``start`` and ``stop`` before the base ``__init__`` runs, so the
    base can already read :meth:`structure_fields`.

    Attributes
    ----------
    start, stop : int
        The first and last unrolled time step.
    """

    def __init__(self, *, start: int, stop: int, **kwds: Any) -> None:
        self.start = start
        self.stop = stop
        super().__init__(**kwds)

    @property
    def time_steps(self) -> list[int]:
        """list of int: ``list(range(start, stop + 1))``."""
        return list(range(self.start, self.stop + 1))

    def structure_fields(self) -> munch.Munch:
        """``Munch(start, stop, T)`` with ``T`` = :attr:`time_steps`."""
        return dbn_time_fields(self.start, self.stop)


class UnrolledHMMMixin(UnrolledDBNMixin):
    """A representation of an HMM unrolled (as a DBN) over ``start..stop``.

    Attributes
    ----------
    start, stop : int
        The first and last unrolled time step.
    hidden_to_internal : dict
        The map from hidden-state labels to indices of the HMM's ``"matvec"``
        representation.
    """

    def __init__(self, *, hidden_to_internal: Mapping[Any, int], **kwds: Any) -> None:
        self.hidden_to_internal = hidden_to_internal
        super().__init__(**kwds)

    def structure_fields(self) -> munch.Munch:
        """``Munch(start, stop, T, hmm=Munch(hidden_to_internal))``."""
        return hmm_time_fields(self.start, self.stop, self.hidden_to_internal)


def unrolled_evidence(
    observed: Sequence[Any], start: int, stop: int
) -> dict[tuple[str, int], Any]:
    """The observations (a list) at the times ``start..stop`` as ``{("E", t): label}``.

    These are the evidence of the HMM unrolled as a DBN, whose observed nodes
    are ``("E", t)``.
    """
    return {("E", t): observed[t] for t in range(start, stop + 1)}


class ObservationsEvidenceMixin:
    """``create_model(evidence=...)`` of an unrolled HMM also takes the observations.

    Put it before :class:`UnrolledHMMMixin` in the bases of an HMM
    representation whose backend base class has ``create_model(*,
    evidence=None, ...)``.  The evidence may be a dict ``{("E", t): label}``
    on the unrolled DBN, as for the backend, or the observations as a list or
    tuple indexed by time, as for :func:`~conin.algorithms.inference.map_query`;
    the observations at the times ``start..stop`` are then the evidence.
    """

    # Set by UnrolledHMMMixin.
    start: int
    stop: int

    def create_model(
        self,
        *,
        evidence: dict[Any, Any] | list[Any] | tuple[Any, ...] | None = None,
        **kwds: Any,
    ) -> Any:
        """The backend model for one query (see the backend's ``create_model``).

        Raises
        ------
        InvalidInputError
            If ``evidence`` is a list or tuple without an observation at
            every time ``start..stop``.
        """
        if isinstance(evidence, (list, tuple)):
            if len(evidence) <= self.stop:
                raise InvalidInputError(
                    f"The observations end at time {len(evidence) - 1}, but this "
                    f"representation is unrolled until stop={self.stop}"
                )
            evidence = unrolled_evidence(evidence, self.start, self.stop)
        # The backend base class comes after this mixin in the MRO.
        return super().create_model(evidence=evidence, **kwds)  # type: ignore[misc]

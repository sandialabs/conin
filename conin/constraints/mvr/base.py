from collections.abc import Collection, Mapping, Sequence
from typing import Any, NoReturn, Protocol, TypeVar

import numpy as np
from numpy.typing import NDArray

from conin.exceptions import InvalidInputError
from conin.constraints.base import Constraint
from conin.util.frozen import freeze

FloatArray = NDArray[np.float64]
# The class of an MVR (typing.Self needs Python 3.11).
M = TypeVar("M", bound="BaseMVR")


class HasHiddenStates(Protocol):
    """A hidden Markov model, or anything else with its hidden states.

    The MVR primitives and operators read only the hidden states, so they also
    take the ``"matvec"`` representation of an HMM.
    """

    @property
    def hidden_states(self) -> Sequence[Any]: ...


def _has_product_domain(
    mapping: Mapping[Any, Any], first: Collection[Any], second: Collection[Any]
) -> bool:
    """Whether a mapping is defined on exactly ``first x second``."""
    return len(mapping) == len(first) * len(second) and all(
        (left, right) in mapping for left in first for right in second
    )


def _normalize_time_range(
    time_range: list[int] | None,
    time_horizon: int | None = None,
) -> list[int] | None:
    """Validate a time range and return a copy the MVR owns, or None."""
    if time_range is None:
        return None

    if not (
        isinstance(time_range, list)
        and len(time_range) == 2
        and all(type(time) is int and time >= 0 for time in time_range)
        and time_range[0] <= time_range[1]
    ):
        raise InvalidInputError(
            "time range must be a list of two nonnegative integers, with start <= end"
        )

    if time_horizon is not None and time_range[1] - time_range[0] > time_horizon:
        raise InvalidInputError(
            "time range cannot be longer than the time horizon of an Inhom MVR"
        )

    return list(time_range)


def _checked_name(name: str | None) -> str | None:
    """Return ``name`` if it is a string or None, else raise ``InvalidInputError``."""
    if name is not None and not isinstance(name, str):
        raise InvalidInputError(
            f"name must be a string or None, got {type(name).__name__}"
        )
    return name


class BaseMVR(Constraint):
    """Auxiliary state process tracking a constraint on hidden-state sequences.

    MVRs are immutable (see :class:`~conin.constraints.Constraint`): the
    operators and :meth:`with_name` return new MVRs, and the array
    representation (:attr:`repn`) is read-only.
    """

    family = "mvr"

    hidden_states: list[Any]
    mediation_states: Any
    ini: dict[Any, Any]
    upd: Any
    evl: Any

    _repn: "MVR_MatVecRepn | None"  # numerical representation like HMM_MatVecRepn
    _prefix: bool  # certifies if prefix-free
    _time_range: list[int] | None
    _name: str | None  # optional label for this instance

    def __init__(self) -> None:
        self._set(_repn=None, _prefix=False, _time_range=None, _name=None)

    @property
    def name(self) -> str | None:
        return self._name

    def with_name(self: M, name: str | None) -> M:
        """Return a copy of this MVR named ``name`` (a string or ``None``).

        The operators return unnamed MVRs; the name is what the MVR queries
        take as ``target``.
        """
        return self._replace(_name=_checked_name(name))

    @property
    def prefix(self) -> bool:
        return self._prefix

    @property
    def time_range(self) -> list[int] | None:
        return self._time_range

    @property
    def repn(self) -> "MVR_MatVecRepn":
        if self._repn is None:
            return self.initialize()
        return self._repn

    def initialize(self) -> "MVR_MatVecRepn":
        """Convert the MVR into an integer-indexed NumPy array representation."""
        repn = getattr(self, "_repn", None)
        if repn is not None:
            return repn

        ini_array, upd_array, evl_array = self._build_array_repn()

        # A cache: the representation is a function of the (immutable) MVR.
        repn = MVR_MatVecRepn(
            ini_array=ini_array,
            upd_array=upd_array,
            evl_array=evl_array,
        )
        self._set(_repn=repn)

        return repn

    def _build_array_repn(
        self,
    ) -> tuple[
        FloatArray, FloatArray | list[FloatArray], FloatArray | list[FloatArray]
    ]:
        raise NotImplementedError(
            "_build_array_repn must be implemented by subclasses."
        )

    def prune(self) -> "BaseMVR":
        """Return an equivalent MVR with unreachable mediation states removed."""
        raise NotImplementedError("prune must be implemented by subclasses.")


class HomMVR(BaseMVR):
    """Time-homogeneous mediation variable representation."""

    mediation_states: list[Any]
    upd: dict[tuple[Any, Any], Any]
    evl: dict[Any, bool]

    def __init__(
        self,
        *,
        hidden_states: list[Any],
        mediation_states: list[Any],
        ini: dict[Any, Any],
        upd: dict[tuple[Any, Any], Any],
        evl: dict[Any, bool],
        time_range: list[int] | None = None,
        name: str | None = None,
    ) -> None:
        # Validation
        if len(hidden_states) == 0:
            raise InvalidInputError("hidden_states must be nonempty")

        if len(mediation_states) == 0:
            raise InvalidInputError("mediation_states must be nonempty")

        h_space = set(hidden_states)
        m_space = set(mediation_states)

        # duplicates
        if len(hidden_states) != len(set(hidden_states)):
            raise InvalidInputError("hidden_states must not contain duplicates")

        if len(mediation_states) != len(set(mediation_states)):
            raise InvalidInputError("mediation_states must not contain duplicates")

        # ini
        if h_space != set(ini.keys()):
            raise InvalidInputError("domain(keys) of ini must match hidden_states")

        if not set(ini.values()) <= m_space:
            raise InvalidInputError(
                "range(values) of ini must be contained in mediation_states"
            )

        # upd
        if not _has_product_domain(upd, m_space, h_space):
            raise InvalidInputError(
                "domain(keys) of upd must match mediation_states x hidden_states"
            )

        if not set(upd.values()) <= m_space:
            raise InvalidInputError(
                "range(values) of upd must be contained in mediation_states"
            )

        # evl
        if m_space != set(evl.keys()):
            raise InvalidInputError("domain(keys) of evl must match mediation_states")

        if not all(isinstance(v, bool) for v in evl.values()):
            raise InvalidInputError("range(values) of evl must be boolean")

        super().__init__()
        self._set(
            hidden_states=list(hidden_states),
            mediation_states=list(mediation_states),
            ini=dict(ini),
            upd=dict(upd),
            evl=dict(evl),
            _time_range=_normalize_time_range(time_range),
            _name=_checked_name(name),
        )
        # Build repn
        self.initialize()

    def prune(self) -> "HomMVR":
        reachable = set(self.ini.values())
        frontier = list(reachable)

        while frontier:
            m_prev = frontier.pop()

            for h in self.hidden_states:
                m_curr = self.upd[(m_prev, h)]

                if m_curr not in reachable:
                    reachable.add(m_curr)
                    frontier.append(m_curr)

        if len(reachable) == len(self.mediation_states):
            return self

        mediation_states = [m for m in self.mediation_states if m in reachable]

        pruned = HomMVR(
            hidden_states=list(self.hidden_states),
            mediation_states=mediation_states,
            ini=dict(self.ini),
            upd={
                (m, h): self.upd[(m, h)]
                for m in mediation_states
                for h in self.hidden_states
            },
            evl={m: self.evl[m] for m in mediation_states},
            time_range=self._time_range,
            name=self._name,
        )

        return pruned._replace(_prefix=self._prefix)

    def _build_array_repn(self) -> tuple[FloatArray, FloatArray, FloatArray]:
        """Build integer-indexed NumPy arrays for a homogeneous MVR."""
        hidden_to_internal = {h: i for i, h in enumerate(self.hidden_states)}
        mediation_to_internal = {m: i for i, m in enumerate(self.mediation_states)}

        H = len(self.hidden_states)
        M = len(self.mediation_states)

        ini_array = np.zeros((H, M), dtype=float)
        upd_array = np.zeros((H, M, M), dtype=float)
        evl_array = np.zeros((M,), dtype=float)

        # ini_array[h, m]
        for h in self.hidden_states:
            h_idx = hidden_to_internal[h]
            m = self.ini[h]
            m_idx = mediation_to_internal[m]
            ini_array[h_idx, m_idx] = 1.0

        # upd_array[h_curr, m_curr, m_prev]
        for h_curr in self.hidden_states:
            h_idx = hidden_to_internal[h_curr]

            for m_prev in self.mediation_states:
                m_prev_idx = mediation_to_internal[m_prev]

                m_curr = self.upd[(m_prev, h_curr)]
                m_curr_idx = mediation_to_internal[m_curr]

                upd_array[h_idx, m_curr_idx, m_prev_idx] = 1.0

        # evl_array[m]
        for m in self.mediation_states:
            m_idx = mediation_to_internal[m]
            evl_array[m_idx] = float(self.evl[m])

        return ini_array, upd_array, evl_array


class InhomMVR(BaseMVR):
    """MVR whose mediation states, updates, and evaluations vary with time."""

    mediation_states: list[list[Any]]
    upd: list[dict[tuple[Any, Any], Any]]
    evl: list[dict[Any, bool]]
    time_horizon: int

    def __init__(
        self,
        *,
        hidden_states: list[Any],
        mediation_states: list[list[Any]],
        ini: dict[Any, Any],
        upd: list[dict[tuple[Any, Any], Any]],
        evl: list[dict[Any, bool]],
        time_range: list[int] | None = None,
        name: str | None = None,
    ) -> None:
        # Validation
        h_space = set(hidden_states)
        time_horizon = len(mediation_states) - 1

        if len(hidden_states) == 0:
            raise InvalidInputError("hidden_states must be nonempty")

        # duplicates in hidden space
        if len(hidden_states) != len(set(hidden_states)):
            raise InvalidInputError("hidden_states must not contain duplicates")

        if len(mediation_states) == 0:
            raise InvalidInputError("mediation_states must be nonempty")

        if len(evl) != time_horizon + 1:
            raise InvalidInputError("evl and mediation_states must be the same length")

        if len(upd) != time_horizon:
            raise InvalidInputError(
                f"upd length {len(upd)} must be one less than mediation_states length {time_horizon}"
            )

        m_space_prev: set[Any] = set()
        for t, m_states_t in enumerate(mediation_states):
            if len(m_states_t) == 0:
                raise InvalidInputError(
                    f"mediation_states at time {t} must be nonempty"
                )

            # duplicates in mediation space
            if len(m_states_t) != len(set(m_states_t)):
                raise InvalidInputError(
                    f"mediation_states at time {t} must not contain duplicates"
                )
            m_space = set(m_states_t)

            # ini
            if t == 0:
                if h_space != set(ini.keys()):
                    raise InvalidInputError(
                        "domain(keys) of ini must match hidden_states"
                    )

                if not set(ini.values()) <= m_space:
                    raise InvalidInputError(
                        "range(values) of ini must be contained in mediation_states at time 0"
                    )

            # upd
            if t > 0:
                upd_t_minus_1 = upd[t - 1]

                if not _has_product_domain(upd_t_minus_1, m_space_prev, h_space):
                    raise InvalidInputError(
                        f"domain(keys) of upd at time {t - 1} must match mediation_states x hidden_states"
                    )

                if not set(upd_t_minus_1.values()) <= m_space:
                    raise InvalidInputError(
                        f"range(values) of upd at time {t - 1} must be contained in mediation_states"
                    )

            # evl
            evl_t = evl[t]

            if m_space != set(evl_t.keys()):
                raise InvalidInputError(
                    f"domain(keys) of evl at time {t} must match mediation_states"
                )

            if not all(isinstance(v, bool) for v in evl_t.values()):
                raise InvalidInputError(
                    f"range(values) of evl at time {t} must be boolean"
                )

            m_space_prev = m_space

        super().__init__()
        self._set(
            hidden_states=list(hidden_states),
            mediation_states=[
                list(mediation_states_t) for mediation_states_t in mediation_states
            ],
            ini=dict(ini),
            upd=[dict(upd_t) for upd_t in upd],
            evl=[dict(evl_t) for evl_t in evl],
            time_horizon=time_horizon,
            _time_range=_normalize_time_range(time_range, time_horizon),
            _name=_checked_name(name),
        )
        # Build repn
        self.initialize()

    def prune(self) -> "InhomMVR":
        reachable = [set(self.ini.values())]

        for t in range(self.time_horizon):
            reachable.append(
                {self.upd[t][(m, h)] for m in reachable[t] for h in self.hidden_states}
            )

        if all(
            len(reachable_t) == len(m_states_t)
            for reachable_t, m_states_t in zip(reachable, self.mediation_states)
        ):
            return self

        mediation_states = [
            [m for m in m_states_t if m in reachable_t]
            for m_states_t, reachable_t in zip(self.mediation_states, reachable)
        ]

        pruned = InhomMVR(
            hidden_states=list(self.hidden_states),
            mediation_states=mediation_states,
            ini=dict(self.ini),
            upd=[
                {
                    (m, h): self.upd[t][(m, h)]
                    for m in mediation_states[t]
                    for h in self.hidden_states
                }
                for t in range(self.time_horizon)
            ],
            evl=[
                {m: self.evl[t][m] for m in mediation_states[t]}
                for t in range(self.time_horizon + 1)
            ],
            time_range=self._time_range,
            name=self._name,
        )

        return pruned._replace(_prefix=self._prefix)

    def _build_array_repn(
        self,
    ) -> tuple[FloatArray, list[FloatArray], list[FloatArray]]:
        """Build integer-indexed NumPy arrays for an inhomogeneous MVR."""
        hidden_to_internal = {h: i for i, h in enumerate(self.hidden_states)}

        mediation_to_internal = [
            {m: i for i, m in enumerate(m_states_t)}
            for m_states_t in self.mediation_states
        ]

        H = len(self.hidden_states)
        T = self.time_horizon

        # ini_array[h, m_0]
        M0 = len(self.mediation_states[0])
        ini_array = np.zeros((H, M0), dtype=float)

        for h in self.hidden_states:
            h_idx = hidden_to_internal[h]

            m0 = self.ini[h]
            m0_idx = mediation_to_internal[0][m0]

            ini_array[h_idx, m0_idx] = 1.0

        # evl_array[t][m_t]
        evl_array: list[FloatArray] = []

        for t in range(T + 1):
            Mt = len(self.mediation_states[t])
            eval_t = np.zeros((Mt,), dtype=float)

            for m in self.mediation_states[t]:
                m_idx = mediation_to_internal[t][m]
                eval_t[m_idx] = float(self.evl[t][m])

            evl_array.append(eval_t)

        # upd_array[t][h_curr, m_curr, m_prev]. t indexes the transition from time t to time t + 1.
        upd_array: list[FloatArray] = []

        for t in range(T):
            M_prev = len(self.mediation_states[t])
            M_curr = len(self.mediation_states[t + 1])

            update_t = np.zeros((H, M_curr, M_prev), dtype=float)

            for h_curr in self.hidden_states:
                h_idx = hidden_to_internal[h_curr]

                for m_prev in self.mediation_states[t]:
                    m_prev_idx = mediation_to_internal[t][m_prev]

                    m_curr = self.upd[t][(m_prev, h_curr)]
                    m_curr_idx = mediation_to_internal[t + 1][m_curr]

                    update_t[h_idx, m_curr_idx, m_prev_idx] = 1.0

            upd_array.append(update_t)

        return ini_array, upd_array, evl_array


def _as_float_array(value: Any, name: str) -> FloatArray:
    """Convert ``value`` to a NumPy float array, or raise ``InvalidInputError``.

    Without this, ragged nested lists and non-numeric entries surface as a
    NumPy ``ValueError`` or as an object array that fails a later check.
    """
    try:
        return np.asarray(value, dtype=float)
    except (TypeError, ValueError):
        raise InvalidInputError(
            f"{name} must be a rectangular array of numbers."
        ) from None


def _is_3d(value: Any) -> bool:
    try:
        return np.asarray(value, dtype=float).ndim == 3
    except (TypeError, ValueError):
        return False


def _is_per_time_upd(upd_array: Any) -> bool:
    """Whether ``upd_array`` is a list of per-transition arrays (inhomogeneous).

    A list counts as per-transition if it is empty, holds a NumPy array, or
    every item is 3D. Any other list (for example a plain nested list for a
    homogeneous MVR) is one array.
    """
    return isinstance(upd_array, list) and (
        len(upd_array) == 0
        or any(isinstance(item, np.ndarray) for item in upd_array)
        or all(_is_3d(item) for item in upd_array)
    )


def _read_only(array: Any) -> Any:
    """Return a read-only copy of ``array`` (or of each array in a list)."""
    if isinstance(array, list):
        return [_read_only(a) for a in array]
    array = np.array(array)
    array.setflags(write=False)
    return array


class MVR_MatVecRepn:
    """Integer-indexed NumPy representation of a homogeneous or inhomogeneous MVR.

    It is immutable: the arrays (``ini_array``, ``upd_array``, ``evl_array``,
    ``ini_idx``, ``next_idx``) are read-only copies of the inputs, the lists
    are read-only, and assigning or deleting an attribute after construction
    raises ``AttributeError``, so it cannot be changed through an MVR or a
    representation that shares it.
    """

    # The homogeneous MVRs have one upd_array, evl_array and next_idx; the
    # inhomogeneous ones a list of them, one per time step.
    ini_array: FloatArray
    upd_array: Any
    evl_array: Any
    ini_idx: NDArray[np.intp]
    next_idx: Any
    num_hidden_states: int
    hidden_states: list[int]
    num_mediation_states: Any
    mediation_states: Any
    time_horizon: int

    def __init__(
        self,
        *,
        ini_array: Any,
        upd_array: Any,
        evl_array: Any,
        check_errors: bool = True,
    ) -> None:
        self.load_ini_array(ini_array, check_errors=check_errors)
        self.load_upd_array(upd_array, check_errors=check_errors)
        self.load_evl_array(evl_array, check_errors=check_errors)

        if check_errors:
            self.check_dimensions()

        self.load_dimensions()
        self.load_index_maps()
        self._freeze()

    def _freeze(self) -> None:
        for name in ("ini_array", "upd_array", "evl_array", "ini_idx", "next_idx"):
            object.__setattr__(self, name, _read_only(getattr(self, name)))
        for name in ("hidden_states", "mediation_states", "num_mediation_states"):
            object.__setattr__(self, name, freeze(getattr(self, name)))
        object.__setattr__(self, "_frozen", True)

    def __setattr__(self, name: str, value: Any) -> None:
        if getattr(self, "_frozen", False):
            raise AttributeError(
                f"{type(self).__name__} is immutable; cannot set {name!r}"
            )
        object.__setattr__(self, name, value)

    def __delattr__(self, name: str) -> NoReturn:
        raise AttributeError(
            f"{type(self).__name__} is immutable; cannot delete {name!r}"
        )

    def __setstate__(self, state: dict[str, Any]) -> None:
        # copy.deepcopy and pickle give writeable arrays; make them read-only again.
        self.__dict__.update(state)
        self._freeze()

    def load_index_maps(self) -> None:
        """Cache deterministic initial and successor indices."""
        self.ini_idx = self.ini_array.argmax(axis=1)

        if isinstance(self.upd_array, list):
            self.next_idx = [upd_t.argmax(axis=1) for upd_t in self.upd_array]
        else:
            self.next_idx = self.upd_array.argmax(axis=1)

    def load_ini_array(self, ini_array: Any, check_errors: bool = True) -> None:
        ini_array = _as_float_array(ini_array, "ini_array")

        if check_errors:
            if ini_array.ndim != 2:
                raise InvalidInputError("ini_array must be a 2D array.")

            if not np.all(ini_array >= 0):
                raise InvalidInputError("ini_array entries must be nonnegative.")

            if not np.all(np.isclose(ini_array, 0) | np.isclose(ini_array, 1)):
                raise InvalidInputError("ini_array entries must be binary.")

            row_sums = ini_array.sum(axis=1)
            if not np.all(np.isclose(row_sums, 1)):
                raise InvalidInputError("ini_array rows must sum to 1.")

        self.ini_array = ini_array

    def load_upd_array(self, upd_array: Any, check_errors: bool = True) -> None:
        """Load updates; alignment may bypass validation with ``check_errors=False``."""
        if _is_per_time_upd(upd_array):
            upd_array = [
                _as_float_array(arr, f"upd_array[{t}]")
                for t, arr in enumerate(upd_array)
            ]
        else:
            upd_array = _as_float_array(upd_array, "upd_array")

        if check_errors:
            upd_arrays = upd_array if isinstance(upd_array, list) else [upd_array]

            for t, arr in enumerate(upd_arrays):
                if arr.ndim != 3:
                    raise InvalidInputError(
                        f"upd_array at index {t} must be a 3D array."
                    )

                if not np.all(arr >= 0):
                    raise InvalidInputError(
                        f"upd_array at index {t} entries must be nonnegative."
                    )

                if not np.all(np.isclose(arr, 0) | np.isclose(arr, 1)):
                    raise InvalidInputError(
                        f"upd_array at index {t} entries must be binary."
                    )

                # For every h_curr and m_prev, exactly one m_curr is selected.
                sums = arr.sum(axis=1)
                if not np.all(np.isclose(sums, 1)):
                    raise InvalidInputError(
                        f"upd_array at index {t} must sum to 1 over the current mediation axis."
                    )

        self.upd_array = upd_array

    def load_evl_array(self, evl_array: Any, check_errors: bool = True) -> None:
        # A list is per-time if the updates are, or if it holds NumPy arrays;
        # a plain list of numbers is the homogeneous evaluation vector.
        if isinstance(evl_array, list) and (
            isinstance(self.upd_array, list)
            or any(isinstance(item, np.ndarray) for item in evl_array)
        ):
            evl_array = [
                _as_float_array(arr, f"evl_array[{t}]")
                for t, arr in enumerate(evl_array)
            ]
        else:
            evl_array = _as_float_array(evl_array, "evl_array")

        if check_errors:
            evl_arrays = evl_array if isinstance(evl_array, list) else [evl_array]

            for t, arr in enumerate(evl_arrays):
                if arr.ndim != 1:
                    raise InvalidInputError(
                        f"evl_array at index {t} must be a 1D array."
                    )

                if not np.all(arr >= 0):
                    raise InvalidInputError(
                        f"evl_array at index {t} entries must be nonnegative."
                    )

                if not np.all(np.isclose(arr, 0) | np.isclose(arr, 1)):
                    raise InvalidInputError(
                        f"evl_array at index {t} entries must be binary."
                    )

        self.evl_array = evl_array

    def check_dimensions(self) -> None:
        if isinstance(self.evl_array, list) != isinstance(self.upd_array, list):
            raise InvalidInputError(
                "evl_array and upd_array must either both be lists or both be arrays."
            )

        H_init, M_init = self.ini_array.shape

        # Homogeneous case
        if not isinstance(self.evl_array, list):
            H_update, M_curr, M_prev = self.upd_array.shape
            M_eval = self.evl_array.shape[0]

            if H_update != H_init:
                raise InvalidInputError(
                    "upd_array hidden dimension must match ini_array hidden dimension."
                )

            if M_eval != M_init:
                raise InvalidInputError(
                    "evl_array mediation dimension must match ini_array mediation dimension."
                )

            if M_curr != M_init or M_prev != M_init:
                raise InvalidInputError(
                    "homogeneous upd_array mediation dimensions must both match ini_array mediation dimension."
                )

            return

        # Inhomogeneous case
        if len(self.evl_array) == 0:
            raise InvalidInputError("evl_array list must be nonempty.")

        if len(self.upd_array) != len(self.evl_array) - 1:
            raise InvalidInputError(
                "upd_array list length must be one less than evl_array list length."
            )

        M_eval_0 = self.evl_array[0].shape[0]

        if M_eval_0 != M_init:
            raise InvalidInputError(
                "evl_array[0] mediation dimension must match ini_array mediation dimension."
            )

        for t, update_t in enumerate(self.upd_array):
            H_update_t, M_curr, M_prev = update_t.shape

            if H_update_t != H_init:
                raise InvalidInputError(
                    f"upd_array[{t}] hidden dimension must match ini_array hidden dimension."
                )

            M_eval_prev = self.evl_array[t].shape[0]
            M_eval_curr = self.evl_array[t + 1].shape[0]

            if M_prev != M_eval_prev:
                raise InvalidInputError(
                    f"upd_array[{t}] previous mediation dimension must match evl_array[{t}]."
                )

            if M_curr != M_eval_curr:
                raise InvalidInputError(
                    f"upd_array[{t}] current mediation dimension must match evl_array[{t + 1}]."
                )

    def load_dimensions(self) -> None:
        self.num_hidden_states = self.ini_array.shape[0]
        self.hidden_states = list(range(self.num_hidden_states))

        # Homogeneous case
        if not isinstance(self.evl_array, list):
            self.num_mediation_states = self.ini_array.shape[1]
            self.mediation_states = list(range(self.num_mediation_states))
            return

        # Inhomogeneous case.
        self.time_horizon = len(self.evl_array) - 1
        self.num_mediation_states = [arr.shape[0] for arr in self.evl_array]
        self.mediation_states = [
            list(range(num_states)) for num_states in self.num_mediation_states
        ]

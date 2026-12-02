"""Reusable oracle constraints.

Each ``*_constraint`` function returns an
:class:`~conin.constraints.OracleConstraint` that checks a candidate
assignment of states (a dict, e.g. mapping time indices to state values).  The ``and``/``or``/``xor``/``not`` combinators
build new oracle constraints from existing ones.
"""

import inspect
from collections.abc import Iterable, Sequence
from typing import Any

from .constraint import OracleConstraint, oracle_constraint_fn


def constraint_name() -> str:
    """Return the name of the calling function.

    This helper is used internally when naming generated constraints.
    """
    return inspect.stack()[1].function


def _as_seq(states: dict[Any, Any]) -> list[Any]:
    """Convert a dict with sortable keys into an ordered list of values.

    This is a convenience helper for constraints that are inherently
    sequential (ordering, time-frame, etc.).  The dict keys are sorted so
    that ``{0: "rainy", 1: "sunny", 2: "rainy"}`` becomes
    ``["rainy", "sunny", "rainy"]``.

    Parameters
    ----------
    states : dict
        Mapping from sortable keys (e.g. time indices) to state values.

    Returns
    -------
    list
        Values ordered by sorted keys.
    """
    return [states[k] for k in sorted(states.keys())]


@oracle_constraint_fn(same_partial_as_func=True)
def all_diff_constraint(states: dict[Any, Any]) -> bool:
    """Require every value in ``states`` to be unique.

    Parameters
    ----------
    states : dict
        Mapping of keys to state values.

    Returns
    -------
    bool
        ``True`` if all values are unique.
    """
    return len(states) == len(set(states.values()))


def always_appears_before(seq: Sequence[Any], val1: Any, val2: Any) -> bool:
    """Check whether all occurrences of ``val1`` precede ``val2``.

    Parameters
    ----------
    seq : list
        Ordered sequence to check.
    val1
        Value that must appear before ``val2``.
    val2
        Value that must not appear before a later ``val1``.

    Returns
    -------
    bool
        ``True`` if no ``val1`` appears after the first ``val2``.
    """
    for index, x1 in enumerate(seq):
        if x1 == val2:
            for index2 in range(index + 1, len(seq)):
                if seq[index2] == val1:
                    return False
            return True
    return True


def always_appears_before_constraint(val1: Any, val2: Any) -> OracleConstraint:
    @oracle_constraint_fn(name=constraint_name(), same_partial_as_func=True)
    def constraint(states: dict[Any, Any]) -> bool:
        return always_appears_before(_as_seq(states), val1, val2)

    return constraint


def appears_at_least_once_before_constraint(val1: Any, val2: Any) -> OracleConstraint:
    """Return a constraint requiring ``val1`` before the first ``val2``.

    Parameters
    ----------
    val1
        Value that must appear before ``val2``.
    val2
        Value whose first occurrence is checked.

    Returns
    -------
    OracleConstraint
        Constraint that evaluates sequences according to this rule.
    """

    @oracle_constraint_fn(name=constraint_name(), same_partial_as_func=True)
    def constraint(states: dict[Any, Any]) -> bool:
        seq = _as_seq(states)
        found_val1 = False

        for x in seq:
            if x == val1:
                found_val1 = True
            elif x == val2:
                return found_val1

        return True

    return constraint


def always_appears_after_constraint(val1: Any, val2: Any) -> OracleConstraint:
    """Return a constraint requiring ``val1`` to appear only after ``val2``.

    Parameters
    ----------
    val1
        Value that must appear after ``val2``.
    val2
        Value that must appear before ``val1``.

    Returns
    -------
    OracleConstraint
        Constraint that evaluates sequences according to this rule.
    """

    @oracle_constraint_fn(name=constraint_name(), same_partial_as_func=True)
    def constraint(states: dict[Any, Any]) -> bool:
        return always_appears_before(_as_seq(states), val2, val1)

    return constraint


def appears_at_least_once_after_constraint(val1: Any, val2: Any) -> OracleConstraint:
    """Return a constraint requiring ``val1`` after the first ``val2``.

    Parameters
    ----------
    val1
        Value that must appear after ``val2``.
    val2
        Value whose first occurrence is checked.

    Returns
    -------
    OracleConstraint
        Constraint that evaluates sequences according to this rule.
    """

    # No partial here because val2 could appear at the very last time step
    @oracle_constraint_fn(name=constraint_name())
    def constraint(states: dict[Any, Any]) -> bool:
        seq = _as_seq(states)
        for index1, x1 in enumerate(seq):
            if x1 == val2:
                for index2 in range(index1 + 1, len(seq)):
                    if seq[index2] == val1:
                        return True
                return False
        return True

    return constraint


@oracle_constraint_fn(same_partial_as_func=True)
def citation_constraint(states: dict[Any, Any]) -> bool:
    """Require each value to appear in a single contiguous block.

    For example, ``{0: 1, 1: 1, 2: 2, 3: 2, 4: 7, 5: 7}`` is feasible, but
    ``{0: 1, 1: 1, 2: 2, 3: 2, 4: 7, 5: 7, 6: 2, 7: 2}`` is not.

    Parameters
    ----------
    states : dict
        Mapping of sortable keys to state values.

    Returns
    -------
    bool
        ``True`` if every value appears in one contiguous block.
    """
    seq = _as_seq(states)
    for t1 in range(2, len(seq)):
        if seq[t1] != seq[t1 - 1]:
            for t2 in range(t1 - 2):
                if seq[t2] == seq[t1]:
                    return False
    return True


def has_minimum_number_of_occurrences(
    states: dict[Any, Any], *, val: Any, count: int
) -> bool:
    """Check whether ``val`` appears at least ``count`` times.

    The misspelling in this function name is preserved for API compatibility.

    Parameters
    ----------
    states : dict
        Mapping of keys to state values.
    val
        Value to count.
    count : int
        Minimum allowed number of occurrences.

    Returns
    -------
    bool
        ``True`` if ``val`` appears at least ``count`` times.
    """
    return sum(1 for v in states.values() if v == val) >= count


def has_minimum_number_of_occurrences_constraint(
    *, val: Any, count: int
) -> OracleConstraint:
    """Return a constraint requiring at least ``count`` occurrences of ``val``.

    The misspelling in this function name is preserved for API compatibility.
    """
    return OracleConstraint(
        func=lambda states: has_minimum_number_of_occurrences(
            states, val=val, count=count
        ),
        partial_func=lambda T, states: sum(1 for v in states.values() if v == val)
        + T
        - len(states)
        >= count,
    )


def has_maximum_number_of_occurrences(
    states: dict[Any, Any], *, val: Any, count: int
) -> bool:
    """Check whether ``val`` appears at most ``count`` times.

    The misspelling in this function name is preserved for API compatibility.

    Parameters
    ----------
    states : dict
        Mapping of keys to state values.
    val
        Value to count.
    count : int
        Maximum allowed number of occurrences.

    Returns
    -------
    bool
        ``True`` if ``val`` appears at most ``count`` times.
    """
    return sum(1 for v in states.values() if v == val) <= count


def has_maximum_number_of_occurrences_constraint(
    *, val: Any, count: int
) -> OracleConstraint:
    """Return a constraint requiring at most ``count`` occurrences of ``val``.

    The misspelling in this function name is preserved for API compatibility.
    """

    @oracle_constraint_fn(name=constraint_name(), same_partial_as_func=True)
    def constraint(states: dict[Any, Any]) -> bool:
        return has_maximum_number_of_occurrences(states, val=val, count=count)

    return constraint


def has_exact_number_of_occurrences_constraint(
    *, val: Any, count: int
) -> OracleConstraint:
    """Return a constraint requiring exactly ``count`` occurrences of ``val``.

    The misspelling in this function name is preserved for API compatibility.
    """

    def has_exact_number_of_occurrences(
        states: dict[Any, Any], *, val: Any, count: int
    ) -> bool:
        """
        Check if states has val appear exactly count times

        Parameters:
            states(dict): The state dict to be checked
            val : The hidden state to be counted
            count : The exact number

        Returns:
            bool: True iff satisfied
        """
        return sum(1 for v in states.values() if v == val) == count

    return OracleConstraint(
        func=lambda states: has_exact_number_of_occurrences(
            states, val=val, count=count
        ),
        partial_func=lambda T, states: sum(1 for v in states.values() if v == val)
        <= count
        and sum(1 for v in states.values() if v == val) + T - len(states) >= count,
    )


def appears_at_least_once_constraint(val: Any) -> OracleConstraint:
    """Return a constraint requiring ``val`` to appear at least once.

    Parameters
    ----------
    val
        Value that must appear in the sequence.

    Returns
    -------
    OracleConstraint
        Constraint that evaluates sequences according to this rule.
    """

    @oracle_constraint_fn(name=constraint_name())
    def constraint(states: dict[Any, Any]) -> bool:
        return has_minimum_number_of_occurrences(states, val=val, count=1)

    return constraint


def does_not_occur_constraint(val: Any) -> OracleConstraint:
    """Return a constraint requiring ``val`` to be absent.

    Parameters
    ----------
    val
        Value that must not appear in the sequence.

    Returns
    -------
    OracleConstraint
        Constraint that evaluates sequences according to this rule.
    """

    @oracle_constraint_fn(name=constraint_name(), same_partial_as_func=True)
    def constraint(states: dict[Any, Any]) -> bool:
        return has_maximum_number_of_occurrences(states, val=val, count=0)

    return constraint


def fix_final_state_constraint(val: Any) -> OracleConstraint:
    """Return a constraint requiring the final sequence value to be ``val``.

    Parameters
    ----------
    val
        Required final value.

    Returns
    -------
    OracleConstraint
        Constraint that evaluates sequences according to this rule.
    """

    # No partial because it only involves the final state
    @oracle_constraint_fn(name=constraint_name())
    def constraint(states: dict[Any, Any]) -> bool:
        if not states:
            # Return false if states is empty
            return False
        return states[max(states.keys())] == val

    return constraint


def occurs_only_in_time_frame_constraint(
    val: Any, *, lower_t: int | None = None, upper_t: int | None = None
) -> OracleConstraint:
    """Return a constraint limiting where ``val`` may occur.

    Parameters
    ----------
    val
        Value whose occurrence window is restricted.
    lower_t : int, optional
        Lower index before which ``val`` may not appear. Defaults to ``0``.
    upper_t : int, optional
        Upper window parameter. In the current implementation, ``val`` may not
        appear at indices ``upper_t - 1`` or later. Defaults to ``len(seq)``.

    Returns
    -------
    OracleConstraint
        Constraint that evaluates sequences according to this rule.
    """

    def func(states: dict[Any, Any]) -> bool:
        seq = _as_seq(states)
        lower = 0 if lower_t is None else lower_t
        upper = len(seq) if upper_t is None else upper_t

        return (seq[0:lower].count(val) == 0) and (
            seq[upper - 1 : len(seq)].count(val) == 0
        )

    def partial_func(T: int, states: dict[Any, Any]) -> bool:
        # The forbidden indices of the full sequence (of length T), as in
        # func; the prefix is infeasible iff it already has val at one of them.
        seq = _as_seq(states)
        lower = 0 if lower_t is None else lower_t
        upper = T if upper_t is None else upper_t
        full = range(T)
        forbidden = set(full[0:lower]) | set(full[upper - 1 : T])
        return not any(seq[i] == val for i in forbidden if i < len(seq))

    return OracleConstraint(
        func=func, partial_func=partial_func, name=constraint_name()
    )


def occurs_at_least_once_in_time_frame_constraint(
    val: Any, *, lower_t: int | None = None, upper_t: int | None = None
) -> OracleConstraint:
    """Return a constraint requiring ``val`` inside a time window.

    Parameters
    ----------
    val
        Value that must appear in the time window.
    lower_t : int, optional
        Inclusive lower index. Defaults to ``0``.
    upper_t : int, optional
        Exclusive upper index. Defaults to ``len(seq)``.

    Returns
    -------
    OracleConstraint
        Constraint that evaluates sequences according to this rule.
    """

    def func(states: dict[Any, Any]) -> bool:
        seq = _as_seq(states)
        lower = 0 if lower_t is None else lower_t
        upper = len(seq) if upper_t is None else upper_t

        return seq[lower:upper].count(val) >= 1

    def partial_func(T: int, states: dict[Any, Any]) -> bool:
        # The window of the full sequence (of length T), as in func; the prefix
        # can still be completed unless the whole window is in it and has no val.
        seq = _as_seq(states)
        lower = 0 if lower_t is None else lower_t
        upper = T if upper_t is None else upper_t
        window = range(T)[lower:upper]
        if any(i >= len(seq) for i in window):
            return True
        return any(seq[i] == val for i in window)

    return OracleConstraint(func=func, partial_func=partial_func)


# ------------------------------------------
# Modifications one can make to constraints
# ------------------------------------------


def or_constraints(constraints: Iterable[OracleConstraint]) -> OracleConstraint:
    """Return a constraint satisfied when any input constraint is satisfied.

    Parameters
    ----------
    constraints : iterable of OracleConstraint
        Constraints to combine.

    Returns
    -------
    OracleConstraint
        Combined disjunctive constraint.
    """
    # A tuple, since the functions below iterate over it on every call
    constraints = tuple(constraints)
    name = "or(" + "_".join(constraint.name for constraint in constraints) + ")"

    def or_func(states: dict[Any, Any]) -> bool:
        for constraint in constraints:
            if constraint(states):
                return True
        return False

    def or_partial_func(T: int, states: dict[Any, Any]) -> bool:
        for constraint in constraints:
            if constraint.partial_func(T, states):
                return True
        return False

    return OracleConstraint(func=or_func, partial_func=or_partial_func, name=name)


def xor_constraints(constraints: Iterable[OracleConstraint]) -> OracleConstraint:
    """Return a constraint satisfied when exactly one input is satisfied.

    Parameters
    ----------
    constraints : iterable of OracleConstraint
        Constraints to combine.

    Returns
    -------
    OracleConstraint
        Combined exclusive-or constraint.
    """
    # A tuple, since the functions below iterate over it on every call
    constraints = tuple(constraints)
    name = "xor(" + "_".join(constraint.name for constraint in constraints) + ")"

    def xor_func(states: dict[Any, Any]) -> bool:
        at_least_one_true = False
        for constraint in constraints:
            if constraint(states):
                if at_least_one_true:
                    return False
                at_least_one_true = True

        if at_least_one_true:
            return True
        return False

    # Not a strong partial_func, it's false only if all partial_funcs are false
    # Same as or_partial_func actually
    def xor_partial_func(T: int, states: dict[Any, Any]) -> bool:
        for constraint in constraints:
            if constraint.partial_func(T, states):
                return True
        return False

    return OracleConstraint(func=xor_func, partial_func=xor_partial_func, name=name)


def not_constraint(constraint: OracleConstraint) -> OracleConstraint:
    """Return a constraint that negates another constraint.

    The negated constraint cannot generally provide a strong ``partial_func``.

    Parameters
    ----------
    constraint : OracleConstraint
        Constraint to negate.

    Returns
    -------
    OracleConstraint
        Constraint whose value is ``not constraint(states)``.
    """
    name = "not(" + constraint.name + ")"

    # No partial func for not_constraint
    @oracle_constraint_fn(name=name)
    def not_func(states: dict[Any, Any]) -> bool:
        return not constraint(states)

    return not_func


def and_constraints(constraints: Iterable[OracleConstraint]) -> OracleConstraint:
    """Return a constraint satisfied when every input constraint is satisfied.

    For most models, adding each constraint separately is preferable. This helper
    is useful when constraints need to be composed before they are passed to a
    model.

    Parameters
    ----------
    constraints : iterable of OracleConstraint
        Constraints to combine.

    Returns
    -------
    OracleConstraint
        Combined conjunctive constraint.
    """
    # A tuple, since the functions below iterate over it on every call
    constraints = tuple(constraints)
    name = "and(" + "_".join(constraint.name for constraint in constraints) + ")"

    def and_func(states: dict[Any, Any]) -> bool:
        for constraint in constraints:
            if not constraint(states):
                return False
        return True

    def and_partial_func(T: int, states: dict[Any, Any]) -> bool:
        for constraint in constraints:
            if not constraint.partial_func(T, states):
                return False
        return True

    return OracleConstraint(func=and_func, partial_func=and_partial_func, name=name)

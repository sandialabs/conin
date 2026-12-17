"""Truth tables of the logical operators, shared by the constraint families."""

from collections.abc import Iterable

OPERATORS = ("and", "or", "xor", "not")
NAMES = {"and": "all_of", "or": "any_of", "xor": "exactly_one_of", "not": "negate"}


def reduce(op: str, values: Iterable[bool]) -> bool:
    """The truth value of ``op`` applied to ``values``."""
    values = [bool(v) for v in values]
    if op == "and":
        return all(values)
    if op == "or":
        return any(values)
    if op == "xor":
        return sum(values) == 1
    return not values[0]


def reduce_partial(op: str, values: Iterable[bool]) -> bool:
    """Whether a prefix can still be completed, from the parts' answers.

    For ``and`` every part must be completable, for ``or`` and ``xor`` some
    part; ``not`` can't prune (a part's prefix may be completable both ways).
    """
    values = [bool(v) for v in values]
    if op == "and":
        return all(values)
    if op == "not":
        return True
    return any(values)

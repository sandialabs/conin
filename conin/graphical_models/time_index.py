import dataclasses
from abc import ABC, abstractmethod


class TimeExpression(ABC):
    """A time step written in terms of a :class:`TimeIndex`, such as ``t - 1``.

    ``+`` and ``-`` with integers or other time expressions build new
    expressions; ``value()`` evaluates them at the index's current value.
    """

    @abstractmethod
    def value(self) -> int:
        """The time step at the index's current value."""

    def __add__(self, other: "TimeExpression | int") -> "TimeExpression":
        if isinstance(other, TimeExpression):
            return AddNode(self, other)
        else:
            if other == 0:
                return self
            return AddNode(self, TimeConstant(other))

    # The reflected operators only run for an ``other`` that is not a time
    # expression: for one, ``other.__add__``/``other.__sub__`` already ran.

    def __radd__(self, other: int) -> "TimeExpression":
        if other == 0:
            return self
        return AddNode(TimeConstant(other), self)

    def __sub__(self, other: "TimeExpression | int") -> "TimeExpression":
        if isinstance(other, TimeExpression):
            return MinusNode(self, other)
        else:
            if other == 0:
                return self
            return MinusNode(self, TimeConstant(other))

    def __rsub__(self, other: int) -> "TimeExpression":
        return MinusNode(TimeConstant(other), self)


@dataclasses.dataclass(frozen=True, slots=True)
class AddNode(TimeExpression):

    left: TimeExpression
    right: TimeExpression

    def value(self) -> int:
        return self.left.value() + self.right.value()


@dataclasses.dataclass(frozen=True, slots=True)
class MinusNode(TimeExpression):

    left: TimeExpression
    right: TimeExpression

    def value(self) -> int:
        return self.left.value() - self.right.value()


class TimeConstant(TimeExpression):

    def __init__(self, value: int) -> None:
        self._value = value

    def value(self) -> int:
        return self._value


class TimeIndex(TimeExpression):
    """The symbolic time index ``t`` of the CPD templates of a DBN.

    Create one, write the time-indexed CPDs against it (``("Z", t)``,
    ``("Z", t - 1)``) and pass it to
    :class:`~conin.graphical_models.DynamicDiscreteBayesianNetwork` as ``t``.
    Unrolling and sampling set its value with ``set_value`` while they
    evaluate the templates.
    """

    def __init__(self) -> None:
        self._value: int | None = None

    def value(self) -> int:
        # None until set_value is called.  DynamicDiscreteBayesianNetwork
        # relies on the TypeError of arithmetic on it to detect CPDs written
        # with another TimeIndex.
        return self._value  # type: ignore[return-value]

    def set_value(self, value: int | None) -> None:
        self._value = value

import copy
import sys
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from types import TracebackType
from typing import Any, TypeVar

import numpy as np

K = TypeVar("K")
K1 = TypeVar("K1")
K2 = TypeVar("K2")

#: The ``rng`` argument of a sampler (see :func:`as_rng`).
RngLike = int | np.random.SeedSequence | np.random.Generator | None


@dataclass(order=True, frozen=True)
class State:
    value: tuple


def as_rng(rng: RngLike = None) -> np.random.Generator:
    """Return a :class:`numpy.random.Generator` for the ``rng`` argument of a sampler.

    ``rng`` is ``None`` (a new generator seeded from the operating system),
    an int or a :class:`numpy.random.SeedSequence` (a new generator with this
    seed), or a :class:`numpy.random.Generator` (returned as is, so that
    successive calls continue its stream), as for
    :func:`numpy.random.default_rng`.
    """
    return np.random.default_rng(rng)


class Util:
    @staticmethod
    def sample_from_vec(
        probabilities: Sequence[float], rng: np.random.Generator
    ) -> int:
        """Draw an index with the given probabilities, using the generator ``rng``."""
        val = rng.random()
        temp = 0.0
        for i in range(len(probabilities)):
            temp += probabilities[i]
            if temp >= val:
                return i
        # The probabilities sum to slightly less than 1 (rounding).
        return len(probabilities) - 1

    @staticmethod
    def normalize_vector(vec: Sequence[float]) -> list[float]:
        total = sum(vec)
        if total == 0:
            return [1 / len(vec) for _ in vec]
        return [float(x) / total for x in vec]  # Convert to float explicitly

    @staticmethod
    def normalize_dictionary(values: dict[K, float]) -> dict[K, float]:
        total = 0.0
        for value in values.values():
            total += value

        normalized_dict = copy.copy(values)
        if total != 0:
            for key in values:
                normalized_dict[key] /= total
        else:
            for key in values:
                normalized_dict[key] = 1 / len(values)
        return normalized_dict

    @staticmethod
    def normalize_2d_dictionary(
        values: dict[tuple[K1, K2], float],
    ) -> dict[tuple[K1, K2], float]:
        sums: dict[K1, float] = {}
        counts: dict[K1, int] = {}
        for (key1, key2), val in values.items():
            if key1 not in sums:
                sums[key1] = 0
                counts[key1] = 0
            sums[key1] += val
            counts[key1] += 1

        normalized_dict: dict[tuple[K1, K2], float] = {}
        for (key1, key2), val in values.items():
            if sums[key1] != 0:
                normalized_val = val / sums[key1]
            else:
                normalized_val = 1 / counts[key1]
            normalized_dict[(key1, key2)] = normalized_val
        return normalized_dict


class try_import:

    def __init__(self) -> None:
        self.success = False

    def __bool__(self) -> bool:
        return self.success

    def __enter__(self) -> "try_import":
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: TracebackType | None,
    ) -> bool:
        if exc_type is ImportError or exc_type is ModuleNotFoundError:
            # Catch import errors
            return True
        elif exc_type is not None:
            # Propogate other exceptions
            return False

        # No import errors, so return
        self.success = True
        return True

    def __str__(self) -> str:
        return str(self.success)


if sys.version_info >= (3, 12):
    from itertools import batched
else:
    #
    # See  https://stackoverflow.com/questions/8290397/how-to-split-an-iterable-in-constant-size-chunks
    #
    # This implementation is fast, but it assumes the iterable has a len() method.
    #
    def batched(iterable: Sequence[Any], n: int = 1) -> Iterator[Sequence[Any]]:
        iterable_len = len(iterable)
        for ndx in range(0, iterable_len, n):
            yield iterable[ndx : min(ndx + n, iterable_len)]

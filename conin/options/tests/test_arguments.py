"""``conin.options.validated``: the keyword arguments of the non-method functions."""

from typing import Annotated

import numpy as np
import pytest
from pydantic import Field

from conin.exceptions import InvalidInputError
from conin.options.arguments import validated


@validated(skip=("target",))
def _f(model, *, n: Annotated[int, Field(ge=1)] = 1, flag: bool = False, target=None):
    """Docstring of _f."""
    return n, flag, target


def test_valid_arguments_pass_through():
    assert _f(None) == (1, False, None)
    assert _f(None, n=3, flag=True, target="anything") == (3, True, "anything")
    # numpy scalars are taken as Python values, as in the options classes.
    assert _f(None, n=np.int64(2)) == (2, False, None)


@pytest.mark.parametrize(
    "kwargs, match",
    [
        (dict(n=0), "n=0: Input should be greater than or equal to 1"),
        (dict(n=2.0), "n=2.0: Input should be a valid integer"),
        (dict(n=True), "n=True: Input should be a valid integer"),
        (dict(flag=1), "flag=1: Input should be a valid boolean"),
    ],
)
def test_invalid_values_raise_invalid_input_error(kwargs, match):
    with pytest.raises(InvalidInputError, match=f"Invalid options for _f: {match}"):
        _f(None, **kwargs)


def test_unknown_keywords_raise_type_error():
    with pytest.raises(
        TypeError,
        match=r"Unexpected options for _f: bogus \(it takes: n, flag, target\)",
    ):
        _f(None, bogus=1)


def test_wraps_the_function():
    assert _f.__name__ == "_f" and _f.__doc__ == "Docstring of _f."

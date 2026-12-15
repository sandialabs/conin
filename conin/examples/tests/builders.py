"""The example builders of ``conin.examples``, for parametrized tests.

Used by the tests here and by the tests of the algorithms that solve the
examples.
"""

import importlib
import inspect

import pytest

from conin.examples import families
from conin.util import try_import

with try_import() as smoek_available:
    import smoek  # noqa: F401

with try_import() as pytoulbar2_available:
    import pytoulbar2  # noqa: F401

MODULES = [
    "markov_network",
    "bayesian_network",
    "dynamic_bayesian_network",
    "hidden_markov_model",
]


def _builders(module_name):
    module = importlib.import_module(f"conin.examples.{module_name}")
    return [
        f
        for name, f in inspect.getmembers(module, inspect.isfunction)
        if f.__module__ == module.__name__ and not name.startswith("_")
    ]


def _takes_family(builder):
    return "family" in inspect.signature(builder).parameters


def example_cases(modules=MODULES):
    """A ``pytest.param(builder, family)`` for each example and family.

    ``family`` is None for an unconstrained example; ids are ``name`` or
    ``name[family]``.
    """
    cases = []
    for module_name in modules:
        for builder in _builders(module_name):
            if _takes_family(builder):
                for family in families(builder):
                    cases.append(
                        pytest.param(
                            builder, family, id=f"{builder.__name__}[{family}]"
                        )
                    )
            else:
                cases.append(pytest.param(builder, None, id=builder.__name__))
    return cases


def build(builder, family):
    """Build an example, skipping the test if its family's package is missing."""
    if family == "smoek" and not smoek_available:
        pytest.skip("smoek not installed")
    return builder(family=family) if family else builder()

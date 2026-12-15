"""The example builders of ``conin.examples``, for parametrized tests.

Used by the tests here and by the tests of the algorithms that solve the
examples.
"""

import importlib
import inspect

import pytest

from conin.util import try_import

with try_import() as smoek_available:
    import smoek  # noqa: F401

#: The modules whose builders return ``Munch(pgm=..., solutions=[...])``.
MODEL_MODULES = ["markov_network", "bayesian_network", "dynamic_bayesian_network"]
#: The module whose builders return an HMM (constrained or not).
HMM_MODULE = "hidden_markov_model"


def builders(module_name):
    """A ``pytest.param`` for each public builder of an examples module."""
    module = importlib.import_module(f"conin.examples.{module_name}")
    return [
        pytest.param(f, id=name)
        for name, f in inspect.getmembers(module, inspect.isfunction)
        if f.__module__ == module.__name__ and not name.startswith("_")
    ]


def model_builders():
    return [p for module in MODEL_MODULES for p in builders(module)]


def skip_unless_available(name):
    """Skip the test if example ``name`` needs a missing optional package."""
    if "smoek" in name and not smoek_available:
        pytest.skip(f"{name} needs smoek")

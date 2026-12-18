"""The example builders of ``conin.examples``, for parametrized tests.

Used by the tests here and by the tests of the algorithms that solve the
examples.
"""

import importlib
import inspect

import pytest

from conin.constraints.library import LibraryConstraint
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


#: The families of the forms of the library constraints, for tests of one
#: form (the examples themselves take ``"library"``, ``"pyomo"`` and
#: ``"toulbar2"``).
FORMS = ("smoek", "factor_oracle", "oracle", "recursive", "mvr")


def in_family(model, family):
    """``model`` with its library constraints written in ``family``.

    For tests of one form of a library constraint, e.g. the oracle form of
    ``sticky_h0_count_hmm()`` with ``in_family(sticky_h0_count_hmm(),
    "oracle")``.
    """
    constraints = [
        c.to(family) if isinstance(c, LibraryConstraint) else c
        for c in model.constraints
    ]
    return model.with_constraints(constraints)


def in_family_of(builder, family):
    """``in_family(builder(), family)``, for ``functools.partial``."""
    return in_family(builder(), family)


def build(builder, family):
    """Build an example, skipping the test if its family's package is missing.

    ``family`` is one of :func:`conin.examples.families` or of :data:`FORMS`
    (the library constraint written in that family).
    """
    if family == "smoek" and not smoek_available:
        pytest.skip("smoek not installed")
    if family in FORMS:
        return in_family(builder(), family)
    return builder(family=family) if family else builder()


#: The examples whose integer program is over the 2000 variables and
#: constraints of the license that comes with the gurobipy wheel (the
#: gurobi-tests CI job): 2087 variables.
TOO_BIG_FOR_GUROBI_TRIAL = {
    "wide_bn",
    "wide_last_two_not_both_one_bn",
    "wide_no_adjacent_ones_bn",
}


def skip_if_too_big_for_solver(builder, solver):
    """Skip an integer program test of a wide example when solving with Gurobi.

    The gurobipy wheel's license is limited to 2000 variables and constraints,
    which the wide examples exceed; a full Gurobi license would solve them.
    """
    if solver == "gurobi" and builder.__name__ in TOO_BIG_FOR_GUROBI_TRIAL:
        pytest.skip(
            f"{builder.__name__} is too big for the size-limited Gurobi license"
        )

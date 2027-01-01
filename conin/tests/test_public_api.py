"""The top-level public API, ``conin.__all__`` (doc/sphinx/api_conin.rst)."""

import importlib
import inspect

import pytest

import conin
import conin.algorithms.feasibility
import conin.algorithms.map.full_map
import conin.algorithms.map.full_map.mvr
import conin.algorithms.learning
import conin.algorithms.learning.mvr
import conin.algorithms.other_queries.mvr
import conin.algorithms.sampling.mvr
import conin.algorithms.scoring
import conin.constrained_models
import conin.constraints
import conin.exceptions
import conin.graphical_models
import conin.io
from conin.tests.optional import needs_torch

# Each public name and the subpackage it comes from.
PUBLIC = {
    conin.graphical_models: [
        "DiscreteFactor",
        "DiscreteMarkovNetwork",
        "DiscreteCPD",
        "DiscreteBayesianNetwork",
        "DynamicDiscreteBayesianNetwork",
        "HiddenMarkovModel",
    ],
    conin.constrained_models: ["ConstrainedGraphicalModel"],
    conin.constraints: [
        "Constraint",
        "mvr_constraint_fn",
        "oracle_constraint_fn",
        "pyomo_constraint_fn",
        "smoek_constraint_fn",
        "toulbar2_constraint_fn",
    ],
    conin.algorithms.map: ["map_query"],
    conin.algorithms.scoring: [
        "log_probability_query",
        "log_probability",
        "log_potential",
    ],
    conin.algorithms.feasibility: ["is_feasible"],
    conin.algorithms.learning: ["learn", "supervised_learning"],
    conin.io: ["load_model", "save_model"],
    conin.exceptions: [
        "InvalidInputError",
        "ModelFileError",
    ],
}


def test_all_is_the_public_api():
    expected = [name for names in PUBLIC.values() for name in names]
    assert conin.__all__ == expected


def test_public_names_are_the_subpackage_objects():
    for module, names in PUBLIC.items():
        for name in names:
            assert getattr(conin, name) is getattr(module, name), name


def test_star_import():
    namespace = {}
    exec("from conin import *", namespace)
    assert set(namespace) - {"__builtins__"} == set(conin.__all__)


def test_subpackages_are_loaded():
    for name in [
        "algorithms",
        "config",
        "constrained_models",
        "constraints",
        "exceptions",
        "graphical_models",
        "io",
        "representations",
        "util",
    ]:
        assert hasattr(conin, name), name
    for name in [
        "feasibility",
        "learning",
        "map",
        "sampling",
        "scoring",
    ]:
        assert hasattr(conin.algorithms, name), name
    for name in ["full_map", "marginal_map"]:
        assert hasattr(conin.algorithms.map, name), name


@pytest.mark.parametrize(
    "cls",
    [
        conin.DiscreteMarkovNetwork,
        conin.DiscreteBayesianNetwork,
        conin.DynamicDiscreteBayesianNetwork,
        conin.HiddenMarkovModel,
        conin.ConstrainedGraphicalModel,
    ],
)
def test_models_have_no_check_model(cls):
    # The constructors validate the models, so a model that exists is valid
    # and there is nothing left for a public check_model to check.
    assert not hasattr(cls, "check_model")


def test_exception_hierarchy():
    # InvalidInputError is a ValueError, so callers that caught the
    # ValueErrors CONIN raised before still catch it.
    assert issubclass(conin.InvalidInputError, ValueError)
    assert issubclass(conin.ModelFileError, conin.InvalidInputError)
    assert issubclass(conin.exceptions.InfeasibleQueryError, conin.InvalidInputError)


# The torch MVR modules import their names on first access (see
# test_layering.test_import_conin_does_not_import_torch).
LAZY_MODULES = [
    conin.algorithms.map.full_map.mvr,
    conin.algorithms.learning.mvr,
    conin.algorithms.other_queries.mvr,
    conin.algorithms.sampling.mvr,
]


@pytest.mark.parametrize("module", LAZY_MODULES, ids=lambda m: m.__name__)
def test_lazy_module_lists_and_rejects_names(module):
    assert set(module.__all__) <= set(dir(module))
    with pytest.raises(AttributeError, match="has no attribute 'no_such_name'"):
        module.no_such_name


@needs_torch
@pytest.mark.parametrize("module", LAZY_MODULES, ids=lambda m: m.__name__)
def test_lazy_module_names_resolve(module):
    for name in module.__all__:
        assert callable(getattr(module, name)), name


@pytest.mark.parametrize(
    "package",
    [
        "full_map.unconstrained",
        "full_map.oracle",
        "full_map.recursive",
        "full_map.pyomo",
        "full_map.toulbar2",
        "variable_elimination",
    ],
)
def test_map_query_is_the_only_map_function(package):
    # One public function per task: the MAP algorithms run through
    # map_query(method=...), and their packages export no functions (only
    # result classes).  mvr_marginal_map, a different query, is public until
    # it gets a query function of its own.
    module = importlib.import_module(f"conin.algorithms.map.{package}")
    functions = [
        name
        for name, obj in vars(module).items()
        if not name.startswith("_") and inspect.isfunction(obj)
    ]
    assert functions == []
    assert conin.algorithms.map.full_map.mvr.__all__ == [
        "MvrMarginalMapSolution",
        "MvrViterbiSolution",
        "mvr_marginal_map",
    ]

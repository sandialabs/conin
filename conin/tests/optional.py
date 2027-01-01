"""Skip markers for the optional dependencies, decided without importing them.

pytest-xdist imports every test module in every worker, and importing pgmpy
(with pandas, scipy and scikit-learn) or torch takes seconds, so a test
module should not import them at module level only to decide whether to
skip its tests: these markers just look the packages up
(``importlib.util.find_spec``).  The tests import what they use.  (A
package that is installed but broken is found, so its tests fail instead of
being skipped.)
"""

import importlib.metadata
import importlib.util

import pytest


def installed(name):
    """Whether the top-level package ``name`` is installed (without importing it)."""
    return importlib.util.find_spec(name) is not None


pgmpy_installed = installed("pgmpy")
torch_installed = installed("torch")

needs_pgmpy = pytest.mark.skipif(not pgmpy_installed, reason="pgmpy not installed")
needs_torch = pytest.mark.skipif(not torch_installed, reason="torch not installed")


def _gurobipy_major():
    """The major version of gurobipy (0 if it is not installed)."""
    try:
        return int(importlib.metadata.version("gurobipy").split(".")[0])
    except importlib.metadata.PackageNotFoundError:
        return 0


needs_gurobi_minlp = pytest.mark.skipif(
    _gurobipy_major() < 12, reason="gurobipy (>= 12) not installed"
)
"""The test solves with ``method="minlp"`` (Pyomo's ``gurobi_direct_minlp``).
CI's ``gurobi-tests`` job runs the files that use it."""


needs_mip = pytest.mark.mip
"""The test needs a MIP solver: ``conin/conftest.py`` skips it without one,
and CI's solver jobs select these tests with ``pytest -m mip``.  Use it for
every test that solves with ``integer_program`` (or a Pyomo solver), also as
``pytest.param(..., marks=needs_mip)``."""

"""Test configuration shared by all of CONIN's tests: the ``mip`` marker.

A test that needs a MIP solver (the ``integer_program`` method, or Pyomo
models solved directly) is marked ``mip`` (``needs_mip`` in
:mod:`conin.tests.optional`).  It is skipped when no MIP solver is
installed, and CI runs only the ``mip`` tests (``pytest -m mip``) with each
of the other solvers.  So that no such test goes unmarked, a test that skips
for want of a MIP solver must carry the marker.
"""

import pytest

MIP_SKIP_WORDS = ("mip solver",)
"""A skip whose reason contains one of these (any case) says that the test
needs a MIP solver."""


def pytest_configure(config):
    config.addinivalue_line(
        "markers", "mip: the test needs a MIP solver (skipped without one)"
    )


def pytest_collection_modifyitems(config, items):
    if not any(item.get_closest_marker("mip") for item in items):
        return
    # Imported here: conin.config imports Pyomo, and the solver lookup runs
    # only when a collected test needs it.
    from conin.config import default_mip_solver

    if default_mip_solver is None:
        skip = pytest.mark.skip(reason="no MIP solver installed")
        for item in items:
            if item.get_closest_marker("mip"):
                item.add_marker(skip)


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_makereport(item, call):
    outcome = yield
    report = outcome.get_result()
    if not report.skipped or item.get_closest_marker("mip"):
        return
    reason = str(report.longrepr[-1] if isinstance(report.longrepr, tuple) else "")
    if any(word in reason.lower() for word in MIP_SKIP_WORDS):
        report.outcome = "failed"
        report.longrepr = (
            f"{item.nodeid} skips for want of a MIP solver ({reason!r}) but is "
            "not marked mip: mark it with conin.tests.optional.needs_mip, so "
            "that the solver CI jobs run it"
        )

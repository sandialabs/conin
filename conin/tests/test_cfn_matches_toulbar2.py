"""conin reads CFN files as toulbar2 does (integration tests).

Each test reads a CFN file with ``conin.io`` and solves it with conin's
toulbar2 method, and compares with pytoulbar2 reading the same file, so it
checks the reader and the solver together.  The files are the io test data
in ``conin/io/tests``.
"""

import itertools
import os
import importlib.metadata
import re
import tempfile

import pytest

import conin.io
from conin.algorithms.scoring import log_potential
from conin.util import try_import
from conin.io import load_model, load_cfn
from conin.algorithms.inference import map_query
from conin.graphical_models import DiscreteMarkovNetwork
from conin.constrained_models import ConstrainedGraphicalModel

IO_DATA = os.path.join(os.path.dirname(conin.io.__file__), "tests")


with try_import() as pytoulbar2_available:
    import pytoulbar2


skipif_toulbar2_not_available = pytest.mark.skipif(
    not pytoulbar2_available, reason="pytoulbar2 not installed"
)


# Toulbar2 1.4.0.3 and later require (and earlier versions reject) the
# deltacosts, lb and assigneddeltas parameters of knapsackv functions.
TOULBAR2_KNAPSACKV_DELTAS = pytoulbar2_available and tuple(
    int(part) for part in importlib.metadata.version("pytoulbar2").split(".")[:4]
) >= (1, 4, 0, 3)


KNAPSACK_TEMPLATE = """{"problem":{"name":"p","mustbe":"<1000"},
 "variables":{"w":2, "x":["a","b","c"], "y":3},
 "functions":{"fx":{"scope":["x"],"costs":[0,3,6]},
              "fy":{"scope":["y"],"costs":[0,3,6]},
              "k":{"scope":%s,"type":"%s","params":%s}}}"""


def _toulbar2_format(text):
    """The CFN text in the knapsackv format of the installed toulbar2."""
    if not TOULBAR2_KNAPSACKV_DELTAS or '"deltacosts"' in text:
        return text
    return re.sub(
        r'("weightedvalues"\s*:\s*\[\s*\[.*?\]\s*\])',
        r'\1,"deltacosts":[],"lb":0,"assigneddeltas":0',
        text,
        flags=re.DOTALL,
    )


def _toulbar2_solution(filename=None, string=None):
    """Solve a CFN file directly with pytoulbar2."""
    if string is None:
        with open(filename) as INPUT:
            string = INPUT.read()
    with tempfile.TemporaryDirectory() as tempdir:
        filename = os.path.join(tempdir, "model.cfn")
        with open(filename, "w") as OUTPUT:
            OUTPUT.write(_toulbar2_format(string))
        m = pytoulbar2.CFN(verbose=-1)
        m.Read(filename)
    res = m.Solve()
    return None if res is None else list(res[0])


def _conin_solution(pgm):
    states = map_query(pgm, method="toulbar2").solution.states
    return [pgm.states_of(v).index(states[v]) for v in pgm.nodes]


@skipif_toulbar2_not_available
@pytest.mark.parametrize("name", ["small.cfn", "cancer_mn.cfn", "abc_constrained.cfn"])
def test_map_matches_toulbar2(name):
    filename = os.path.join(IO_DATA, name)
    tb2_solution = _toulbar2_solution(filename)

    pgm = load_model(filename, cost_scale=1e7 if name == "cancer_mn.cfn" else 1.0)
    assert _conin_solution(pgm) == tb2_solution


@skipif_toulbar2_not_available
def test_abc_constrained_vs_unconstrained():
    pgm = load_model(os.path.join(IO_DATA, "abc_constrained.cfn"))
    states = map_query(pgm, method="toulbar2").solution.states
    assert states == {"A": "s0", "B": "s2", "C": "s1"}

    # The extracted unconstrained model has a different MAP solution
    states = map_query(pgm.model, method="toulbar2").solution.states
    assert states == {"A": "s1", "B": "s1", "C": "s1"}


@skipif_toulbar2_not_available
@pytest.mark.parametrize(
    "scope,ftype,params",
    [
        # x == c or y == 1
        (
            '["x","y"]',
            "knapsackv",
            '{"capacity":1,"weightedvalues":[["x",2,1],["y",1,1]]}',
        ),
        # 2*(x == b) + 3*(y == 2) + (w == 1) >= 4, using problem variable indices
        (
            '["w","x","y"]',
            "knapsackv",
            '{"capacity":4,"weightedvalues":[[1,1,2],[2,2,3],[0,1,1]]}',
        ),
        # (x == a) + (y == 0) <= 0, i.e. -(x == a) - (y == 0) >= 0
        (
            '["x","y"]',
            "knapsackv",
            '{"capacity":0,"weightedvalues":[[1,0,-1],[2,0,-1]]}',
        ),
    ],
)
def test_knapsackv_matches_toulbar2(scope, ftype, params):
    text = _toulbar2_format(KNAPSACK_TEMPLATE % (scope, ftype, params))
    tb2_solution = _toulbar2_solution(string=text)
    pgm = load_cfn(string=text)
    assert _conin_solution(pgm) == tb2_solution


@skipif_toulbar2_not_available
def test_knapsack_matches_toulbar2():
    text = """{"problem":{"name":"p","mustbe":"<1000"},
        "variables":{"x":2, "y":2, "z":2},
        "functions":{"fx":{"scope":["x"],"costs":[0,5]},
                     "fy":{"scope":["y"],"costs":[0,1]},
                     "fz":{"scope":["z"],"costs":[0,2]},
                     "k":{"scope":["x","y","z"],"type":"knapsack",
                          "params":{"capacity":3,"weights":[1,2,1]}}}}"""
    tb2_solution = _toulbar2_solution(string=text)
    assert tb2_solution == [0, 1, 1]
    pgm = load_cfn(string=text)
    assert _conin_solution(pgm) == tb2_solution


@skipif_toulbar2_not_available
def test_dumped_linear_constraints_match_toulbar2():
    """Round trip constraints written by pytoulbar2's linear constraint API."""
    builders = [
        lambda m: m.AddGeneralizedLinearConstraint(
            [("x", 1, 2), ("y", 2, 3), ("z", 1, 1)], ">=", 4
        ),
        lambda m: m.AddGeneralizedLinearConstraint([("x", 2, 1), ("z", 0, 1)], "==", 0),
        lambda m: m.AddLinearConstraint([-1, -2], ["y", "z"], "<", -2),
        lambda m: m.AddSumConstraint(["x", "y", "z"], ">", 2),
    ]
    with tempfile.TemporaryDirectory() as tempdir:
        for i, build in enumerate(builders):
            m = pytoulbar2.CFN(verbose=-1)
            m.AddVariable("u", ["p", "q"])
            m.AddVariable("x", ["a", "b", "c"])
            m.AddVariable("y", range(3))
            m.AddVariable("z", ["r", "s"])
            m.AddFunction(["x", "y"], [0, 1, 2, 1, 2, 3, 2, 3, 4])
            m.AddFunction(["u"], [0, 1])
            m.AddFunction(["z"], [0, 1])
            build(m)
            filename = os.path.join(tempdir, f"model{i}.cfn")
            m.Dump(filename)

            tb2_solution = _toulbar2_solution(filename)
            pgm = load_model(filename)
            assert isinstance(pgm, ConstrainedGraphicalModel)
            assert isinstance(pgm.model, DiscreteMarkovNetwork)
            assert _conin_solution(pgm) == tb2_solution
            # Each constraint is binding
            assert _conin_solution(pgm.model) != tb2_solution


def test_cancer_cfn_matches_uai():
    """cancer_mn.cfn was written by Toulbar2 from cancer_mn.uai"""
    uai = load_model(os.path.join(IO_DATA, "cancer_mn.uai"))
    for name in ["cancer_mn.cfn", "cancer_mn_compressed.cfn.gz"]:
        cfn = load_model(os.path.join(IO_DATA, name), cost_scale=1e7)
        assert cfn.nodes == ["x0", "x1", "x2", "x3", "x4"]

        # Compare the normalized log-potentials of all assignments.
        uai_lp = {}
        cfn_lp = {}
        for values in itertools.product([0, 1], repeat=5):
            uai_lp[values] = log_potential(
                uai, {f"var{i}": v for i, v in enumerate(values)}
            )
            cfn_lp[values] = log_potential(
                cfn, {f"x{i}": f"v{v}" for i, v in enumerate(values)}
            )
        uai_max = max(uai_lp.values())
        cfn_max = max(cfn_lp.values())
        for values in uai_lp:
            assert cfn_lp[values] - cfn_max == pytest.approx(
                uai_lp[values] - uai_max, abs=1e-5
            )

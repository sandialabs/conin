"""
Tests for MAP query models that omit the c5 constraints, which are then
generated with cut generation when using the gurobi solver.
"""

import re
from types import SimpleNamespace

import pytest
import pyomo.environ as pyo
import pyomo.opt

from conin.config import default_mip_solver
from conin.examples import markov_network as examples
from conin.graphical_models import random_mn
from conin.constrained_models import ConstrainedGraphicalModel
from conin.algorithms.map.full_map.pyomo.solve import _solve_ip_model
from conin.algorithms.map.results import finish
from conin.representations.pyomo.factor_repn import common
from conin.representations.pyomo import build_pyomo_mn_representation
from conin.algorithms.map.full_map.pyomo.solve import solve_model
from conin.algorithms.map.full_map import fmap_query
from conin.util.progress import messages
from conin.algorithms.map.full_map.pyomo import CutStats
from conin.tests.optional import needs_mip

mip_solver = default_mip_solver
other_mip_solver = pyomo.opt.check_available_solvers("highs", "glpk")
other_mip_solver = other_mip_solver[0] if other_mip_solver else None
try:
    gurobi_available = pyo.SolverFactory("gurobi_persistent").available(
        exception_flag=False
    )
except Exception:
    gurobi_available = False

skipif_no_other_mip_solvers = pytest.mark.skipif(
    not other_mip_solver, reason="No non-gurobi mip solver installed"
)
skipif_gurobi_not_available = pytest.mark.skipif(
    not gurobi_available, reason="gurobi not installed"
)

GUROBI_QUIET = {"OutputFlag": 0}


def _solve(model, **options):
    """Solve a model built here (e.g. with ``omit_c5=True``), as fmap_query does."""
    return finish(_solve_ip_model(model, **options))


def test_omit_c5_model():
    pgm = examples.abc_mn()
    repn = ConstrainedGraphicalModel(pgm).representation("pyomo")
    full = repn.create_model()
    small = repn.create_model(omit_c5=True)

    assert not full.has_omitted_c5
    assert hasattr(full, "c5")
    assert small.has_omitted_c5
    assert not hasattr(small, "c5")
    assert len(small.c5_cuts) == 0
    assert small.nconstraints() < full.nconstraints()


@skipif_gurobi_not_available
@pytest.mark.parametrize("user_cuts", [False, True])
@pytest.mark.parametrize(
    "builder",
    [
        examples.two_nodes_mn,
        examples.abc_mn,
        examples.abc_ranked_mn,
        examples.abc_all_different_mn,
    ],
)
def test_examples_gurobi_cut_generation(builder, user_cuts):
    example = builder()

    full = fmap_query(
        example,
        method="integer_program",
        solver="gurobi",
        solver_options=dict(GUROBI_QUIET),
    )
    assert full.cut_stats is None

    cuts = fmap_query(
        example,
        method="integer_program",
        solver="gurobi",
        use_cut_generation=True,
        c5_user_cuts=user_cuts,
        solver_options=dict(GUROBI_QUIET),
    )
    assert cuts.solution.states == full.solution.states
    assert cuts.solution.solver_objective == pytest.approx(
        full.solution.solver_objective
    )
    assert isinstance(cuts.cut_stats, CutStats)
    assert cuts.cut_stats.num_lazy_cuts > 0
    if not user_cuts:
        assert cuts.cut_stats.num_user_cuts == 0


@skipif_gurobi_not_available
def test_abc_mn_evidence_gurobi_cut_generation():
    example = examples.abc_mn()
    results = fmap_query(
        example,
        method="integer_program",
        solver="gurobi",
        evidence={"B": 0},
        use_cut_generation=True,
        solution_with_evidence=True,
        solver_options=dict(GUROBI_QUIET),
    )
    assert results.solution.states == {"A": 2, "B": 0, "C": 1}


@skipif_gurobi_not_available
def test_gurobi_cut_generation_progress(capsys):
    results = fmap_query(
        examples.abc_mn(),
        method="integer_program",
        solver="gurobi",
        use_cut_generation=True,
        progress=True,
        solver_options=dict(GUROBI_QUIET),
    )
    lines = messages(capsys.readouterr().out)
    assert lines[3:5] == ["Solving with gurobi", "Solved: optimal"]
    assert re.fullmatch(r"Cuts: \d+ lazy, 0 user", lines[5])
    assert results.solution.states == {"A": 2, "B": 2, "C": 1}


@skipif_gurobi_not_available
@needs_mip
@skipif_no_other_mip_solvers
@pytest.mark.parametrize("density", [1.0, 0.7])
@pytest.mark.parametrize("user_cuts", [False, True])
def test_random_gurobi_cut_generation(density, user_cuts):
    for seed in range(10):
        pgm = random_mn(
            num_nodes=10,
            num_factors=15,
            num_states=3,
            max_vars=3,
            density=density,
            rng=seed,
        )
        repn = ConstrainedGraphicalModel(pgm).representation("pyomo")
        ref = _solve(repn.create_model(), solver=other_mip_solver)

        model = repn.create_model(omit_c5=True)
        # MIPGap=0: with Gurobi's default gap (1e-4) it may stop at a
        # solution just below the optimum (seed 6, density 1.0, user cuts).
        results = _solve(
            model,
            solver="gurobi",
            c5_user_cuts=user_cuts,
            solver_options=dict(GUROBI_QUIET, MIPGap=0),
        )
        assert results.solution.solver_objective == pytest.approx(
            ref.solution.solver_objective
        )


@needs_mip
@skipif_no_other_mip_solvers
def test_omit_c5_fallback():
    """
    The c5 constraints are added to the model for solvers that do not
    support cut generation.
    """
    example = examples.abc_mn()
    with pytest.raises(
        NotImplementedError,
        match=r"The c5 constraints were omitted, but cut generation is not supported for solver=",
    ):
        fmap_query(
            example,
            method="integer_program",
            solver=other_mip_solver,
            use_cut_generation=True,
        )


# ---------------------------------------------------------------------
# C5LazyCutGenerator without Gurobi: the callback is called with a fake
# gurobipy, a fake callback interface and the q/r values set by hand or
# by another MIP solver.
# ---------------------------------------------------------------------

FAKE_GRB = SimpleNamespace(
    Callback=SimpleNamespace(MIPSOL="MIPSOL", MIPNODE="MIPNODE", MIPNODE_STATUS="S"),
    OPTIMAL="optimal",
)


class FakeCallback:
    """Records the lazy constraints and cuts the generator adds."""

    def __init__(self, node_status=FAKE_GRB.OPTIMAL):
        self.node_status = node_status
        self.lazy = []
        self.cuts = []

    def cbGetSolution(self, vars):
        pass

    def cbGetNodeRel(self, vars):
        pass

    def cbGet(self, what):
        assert what == FAKE_GRB.Callback.MIPNODE_STATUS
        return self.node_status

    def cbLazy(self, con):
        self.lazy.append(con)

    def cbCut(self, con):
        self.cuts.append(con)


@pytest.fixture
def fake_gurobipy(monkeypatch):
    monkeypatch.setattr(
        common, "gurobipy", SimpleNamespace(GRB=FAKE_GRB), raising=False
    )


def _abc_model_without_c5():
    pgm = examples.abc_mn()
    return (
        ConstrainedGraphicalModel(pgm)
        .representation("pyomo")
        .create_model(omit_c5=True)
    )


def _set_values(model, q_ones, r_values):
    """Set q[i, v] to 1 for (i, v) in q_ones and r[f, x] to r_values.get((f, x), 0)."""
    for key, var in model.q.items():
        var.set_value(1 if key in q_ones else 0)
    for key, var in model.r.items():
        var.set_value(r_values.get(key, 0))


def _c5_row_values(model, cut_key):
    f, i, v, _ = cut_key
    FIV = model._c5_data.FIV
    return sum(model.r[f, x].value for x in FIV[f, i, v]), model.q[i, v].value


def test_c5_generator_finds_the_violated_rows():
    model = _abc_model_without_c5()
    FIV = model._c5_data.FIV
    # One factor row chosen (r = 1) for q = 0 everywhere: each of its
    # variables' c5 rows has sum r = 1 > q = 0.
    f, i, v = next(key for key in sorted(FIV) if len(FIV[key]) > 0)
    x = sorted(FIV[f, i, v])[0]
    _set_values(model, q_ones=set(), r_values={(f, x): 1})

    gen = common.C5LazyCutGenerator(model)
    violated = list(gen._violated_rows(0.5))
    assert violated
    for violation, cut_key in violated:
        assert cut_key[0] == f and cut_key[3] == 1
        total, q_value = _c5_row_values(model, cut_key)
        assert violation == pytest.approx(total - q_value) and total > q_value
    # Every c5 row that is violated is found.
    expected = {
        key + (1,)
        for key in FIV
        if sum(model.r[key[0], xx].value for xx in FIV[key]) > model.q[key[1:]].value
    }
    assert {cut_key for _, cut_key in violated} == expected

    # q = 1 with no row chosen violates the other side (sum r < q).
    _set_values(model, q_ones={(i, v)}, r_values={})
    violated = list(gen._violated_rows(0.5))
    assert {cut_key[3] for _, cut_key in violated} == {-1}
    assert all(cut_key[1:3] == (i, v) for _, cut_key in violated)


def _satisfied(con):
    body = pyo.value(con.body)
    lower, upper = pyo.value(con.lower), pyo.value(con.upper)
    return (lower is None or body >= lower - 1e-9) and (
        upper is None or body <= upper + 1e-9
    )


def test_c5_generator_adds_each_cut_once():
    model = _abc_model_without_c5()
    FIV = model._c5_data.FIV
    gen = common.C5LazyCutGenerator(model)
    f, i, v = key = sorted(FIV)[0]
    upper = gen._get_cut(key + (1,))
    assert gen._get_cut(key + (1,)) is upper
    lower = gen._get_cut(key + (-1,))
    assert lower is not upper
    assert len(model.c5_cuts) == 2

    # The two cuts are the two sides of sum_x r[f, x] == q[i, v].
    x = sorted(FIV[key])[0]
    _set_values(model, q_ones=set(), r_values={(f, x): 1})
    assert not _satisfied(upper) and _satisfied(lower)
    _set_values(model, q_ones={(i, v)}, r_values={})
    assert _satisfied(upper) and not _satisfied(lower)
    _set_values(model, q_ones={(i, v)}, r_values={(f, x): 1})
    assert _satisfied(upper) and _satisfied(lower)


@pytest.mark.usefixtures("fake_gurobipy")
def test_c5_generator_mipnode_adds_the_most_violated_new_rows():
    model = _abc_model_without_c5()
    FIV = model._c5_data.FIV
    # A fractional relaxation: every r is 0.3 and every q is 0, so all the
    # rows with more r terms are more violated.
    for var in model.q.values():
        var.set_value(0)
    for var in model.r.values():
        var.set_value(0.3)

    gen = common.C5LazyCutGenerator(model, user_cuts=True, max_cuts_per_node=3)
    cb = FakeCallback(node_status="not optimal")
    gen(None, cb, FAKE_GRB.Callback.MIPNODE)
    assert cb.cuts == [] and gen.num_user_cuts == 0

    cb = FakeCallback()
    gen(None, cb, FAKE_GRB.Callback.MIPNODE)
    assert len(cb.cuts) == 3 and gen.num_user_cuts == 3
    violations = sorted((0.3 * len(rows) for rows in FIV.values()), reverse=True)
    added = [key for key, con in gen.cuts.items() if con in cb.cuts]
    assert sorted(
        (0.3 * len(FIV[key[:3]]) for key in added), reverse=True
    ) == pytest.approx(violations[:3])

    # The next node skips the rows already added.
    cb2 = FakeCallback()
    gen(None, cb2, FAKE_GRB.Callback.MIPNODE)
    assert len(cb2.cuts) == 3
    assert not set(map(id, cb2.cuts)) & set(map(id, cb.cuts))

    # Without user_cuts, MIPNODE does nothing.
    gen = common.C5LazyCutGenerator(model)
    cb = FakeCallback()
    gen(None, cb, FAKE_GRB.Callback.MIPNODE)
    assert cb.cuts == [] and cb.lazy == []


@needs_mip
@skipif_no_other_mip_solvers
@pytest.mark.usefixtures("fake_gurobipy")
@pytest.mark.parametrize("density", [1.0, 0.7])
@pytest.mark.parametrize("seed", range(5))
def test_c5_lazy_cut_loop_reaches_the_full_model_optimum(seed, density):
    # Emulate Gurobi's lazy constraints: solve the model without c5, let the
    # MIPSOL callback add the violated rows, and solve again until the
    # solution violates none.
    full = random_mn(
        num_nodes=6,
        num_factors=8,
        num_states=3,
        max_vars=3,
        density=density,
        rng=seed,
    )
    repn = build_pyomo_mn_representation(full)
    ref = _solve(repn.create_model(), solver=other_mip_solver)

    model = repn.create_model(omit_c5=True)
    gen = common.C5LazyCutGenerator(model)
    opt = pyo.SolverFactory(other_mip_solver)
    for _ in range(100):
        _, tc, _ = solve_model(opt, model)
        assert tc == "optimal"
        cb = FakeCallback()
        gen(None, cb, FAKE_GRB.Callback.MIPSOL)
        if not cb.lazy:
            break
        assert all(con.parent_component() is model.c5_cuts for con in cb.lazy)
    else:
        pytest.fail("the lazy cut loop did not converge")

    assert gen.num_lazy_cuts > 0
    assert pyo.value(model.o) == pytest.approx(ref.solution.solver_objective)

import pyomo.opt
import pytest

from conin.config import default_mip_solver
from conin.examples.tests.expected import SECOND_BEST, expected_states
from conin.util import try_import
from conin.examples import markov_network as examples
from conin.algorithms.inference import map_query

with try_import() as pytoulbar2_available:
    import pytoulbar2  # noqa: F401

with try_import() as or_topas_available:
    import or_topas  # noqa: F401

mip_solver = default_mip_solver
gurobi_available = len(pyomo.opt.check_available_solvers("gurobi")) > 0


skipif_no_mip_solvers = pytest.mark.skipif(
    not mip_solver, reason="No mip solver installed"
)
skipif_ortopas_not_available = pytest.mark.skipif(
    not or_topas_available, reason="or_topas not installed"
)
skipif_gurobi_not_available = pytest.mark.skipif(
    not gurobi_available, reason="gurobi not installed"
)
skipif_toulbar2_not_available = pytest.mark.skipif(
    not pytoulbar2_available, reason="pytoulbar2 not installed"
)


# ===============================================================================
#
# MIP tests
#
# ===============================================================================


@skipif_no_mip_solvers
def test_abc_mn_mip_evidence():
    """
    Testing abc_mn with Pyomo MIP solvers
    Specifying evidence.
    """
    example = examples.abc_mn()
    evidence = {"B": 0}

    # Results without evidence values
    q = {"A": 2, "C": 1}
    results = map_query(
        example, method="integer_program", solver=mip_solver, evidence=evidence
    )
    assert q == results.solution.states

    # Results with evidence values
    q = {"A": 2, "B": 0, "C": 1}
    results = map_query(
        example,
        method="integer_program",
        solver=mip_solver,
        evidence=evidence,
        solution_with_evidence=True,
    )
    assert q == results.solution.states


@skipif_no_mip_solvers
def test_abc_all_different_mn_pyomo_mip():
    """
    Testing abc_mn with Pyomo MIP solvers
    Constrain the inference to ensure that all variables have different values.
    """
    example = examples.abc_all_different_mn(family="pyomo")

    # without evidence
    q = expected_states("abc_all_different_mn")
    results = map_query(example, method="integer_program", solver=mip_solver)
    assert q == results.solution.states

    # with evidence
    q = {"A": 2, "C": 1}
    evidence = {"B": 0}
    results = map_query(
        example, method="integer_program", solver=mip_solver, evidence=evidence
    )
    assert results.solution.states == q


# ===============================================================================
#
# Toulbar2 tests
#
# ===============================================================================


@skipif_toulbar2_not_available
def test_abc_mn_toulbar2_evidence():
    """
    Testing abc_mn with toulbar2 solver
    Specifying evidence.
    """
    example = examples.abc_mn()
    q = expected_states("abc_mn")
    evidence = {"B": 0}

    # Results without evidence values
    q = {"A": 2, "C": 1}
    results = map_query(
        example,
        method="toulbar2",
        evidence=evidence,
    )
    assert q == results.solution.states

    # Results with evidence values
    q = {"A": 2, "B": 0, "C": 1}
    results = map_query(
        example,
        method="toulbar2",
        evidence=evidence,
        solution_with_evidence=True,
    )
    assert q == results.solution.states


@skipif_toulbar2_not_available
def test_abc_all_different_mn_toulbar2():
    """
    Testing abc_mn with toulbar2 solver
    Constrain the inference to ensure that all variables have different values.
    """
    example = examples.abc_all_different_mn(family="toulbar2")

    # without evidence
    q = expected_states("abc_all_different_mn")
    results = map_query(example, method="toulbar2")
    assert q == results.solution.states

    # with evidence
    q = {"A": 2, "C": 1}
    results = map_query(example, method="toulbar2", evidence={"B": 0})
    assert q == results.solution.states

    # with evidence and include evidence in output
    q = {"A": 2, "B": 0, "C": 1}
    results = map_query(
        example, method="toulbar2", evidence={"B": 0}, solution_with_evidence=True
    )
    assert q == results.solution.states


# ===============================================================================
#
# OR-Topas tests
#
# ===============================================================================


@skipif_no_mip_solvers
@skipif_ortopas_not_available
def test_abc_mn_topas_balas_ask_1_solution():
    example = examples.abc_mn()
    q = expected_states("abc_mn")

    solver_options = dict(
        num_solutions=1,
        rel_opt_gap=None,
        abs_opt_gap=None,
        solver=mip_solver,
        solver_options={},
        pool_manager=None,
        topas_method="balas",
    )
    results = map_query(
        example,
        method="integer_program",
        tee=False,
        solver="or_topas",
        solver_options=solver_options,
    )
    assert len(results.solutions) == 1
    assert q == results.solution.states


@skipif_gurobi_not_available
@skipif_ortopas_not_available
def test_abc_mn_topas_gurobi_ask_1_solution():
    example = examples.abc_mn()
    q = expected_states("abc_mn")

    solver_options = dict(
        num_solutions=1,
        rel_opt_gap=None,
        abs_opt_gap=None,
        solver_options={},
        pool_manager=None,
        topas_method="gurobi_solution_pool",
    )
    results = map_query(
        example,
        method="integer_program",
        tee=False,
        solver="or_topas",
        solver_options=solver_options,
    )
    assert len(results.solutions) == 1
    assert q == results.solution.states


@skipif_no_mip_solvers
@skipif_ortopas_not_available
def test_abc_ranked_mn_topas_balas_ask_2_solution():
    example = examples.abc_ranked_mn()
    q = expected_states("abc_ranked_mn")

    solver_options = dict(
        num_solutions=2,
        rel_opt_gap=None,
        abs_opt_gap=None,
        solver=mip_solver,
        solver_options={},
        pool_manager=None,
        topas_method="balas",
    )
    results = map_query(
        example,
        method="integer_program",
        tee=False,
        solver="or_topas",
        solver_options=solver_options,
    )
    assert len(results.solutions) == 2
    assert q == results.solution.states
    assert results.solutions[0].states == expected_states("abc_ranked_mn")
    assert results.solutions[1].states == SECOND_BEST["abc_ranked_mn"]


@skipif_gurobi_not_available
@skipif_ortopas_not_available
def test_abc_ranked_mn_topas_gurobi_ask_2_solution():
    example = examples.abc_ranked_mn()
    solver_options = dict(
        num_solutions=2,
        rel_opt_gap=None,
        abs_opt_gap=None,
        solver_options={},
        pool_manager=None,
        topas_method="gurobi_solution_pool",
    )
    results = map_query(
        example,
        method="integer_program",
        tee=False,
        solver="or_topas",
        solver_options=solver_options,
    )
    assert len(results.solutions) == 2
    assert results.solution.states == expected_states("abc_ranked_mn")
    assert results.solutions[0].states == expected_states("abc_ranked_mn")
    assert results.solutions[1].states == SECOND_BEST["abc_ranked_mn"]


@skipif_gurobi_not_available
@skipif_ortopas_not_available
def test_abc_ranked_mn_topas_gurobi_ask_2_with_opt_gap_solution():
    example = examples.abc_ranked_mn()
    solver_options = dict(
        num_solutions=2,
        rel_opt_gap=None,
        abs_opt_gap=0,
        solver_options={},
        pool_manager=None,
        topas_method="gurobi_solution_pool",
    )
    results = map_query(
        example,
        method="integer_program",
        tee=False,
        solver="or_topas",
        solver_options=solver_options,
    )
    assert len(results.solutions) == 1
    assert results.solution.states == expected_states("abc_ranked_mn")
    assert results.solutions[0].states == expected_states("abc_ranked_mn")


@skipif_ortopas_not_available
@skipif_no_mip_solvers
def test_abc_ranked_all_different_mn_topas_balas_ask_1_solution():
    example = examples.abc_ranked_all_different_mn(family="pyomo")
    solver_options = dict(
        num_solutions=1,
        rel_opt_gap=None,
        abs_opt_gap=None,
        solver=mip_solver,
        solver_options={},
        pool_manager=None,
        topas_method="balas",
    )
    results = map_query(
        example,
        method="integer_program",
        tee=False,
        solver="or_topas",
        solver_options=solver_options,
    )
    assert len(results.solutions) == 1
    assert results.solution.states == expected_states("abc_ranked_all_different_mn")


@skipif_gurobi_not_available
@skipif_ortopas_not_available
def test_abc_ranked_all_different_mn_topas_balas_ask_2_solution():
    example = examples.abc_ranked_all_different_mn(family="pyomo")
    solver_options = dict(
        num_solutions=2,
        rel_opt_gap=None,
        abs_opt_gap=None,
        solver_options={},
        pool_manager=None,
        topas_method="balas",
    )
    results = map_query(
        example,
        method="integer_program",
        tee=False,
        solver="or_topas",
        solver_options=solver_options,
    )
    assert len(results.solutions) == 2
    assert results.solution.states == expected_states("abc_ranked_all_different_mn")
    assert results.solutions[0].states == expected_states("abc_ranked_all_different_mn")
    assert results.solutions[1].states == SECOND_BEST["abc_ranked_all_different_mn"]


@skipif_gurobi_not_available
@skipif_ortopas_not_available
def test_abc_ranked_all_different_mn_topas_gurobi_ask_1_solution():
    example = examples.abc_ranked_all_different_mn(family="pyomo")
    solver_options = dict(
        num_solutions=1,
        rel_opt_gap=None,
        abs_opt_gap=None,
        solver_options={},
        pool_manager=None,
        topas_method="gurobi_solution_pool",
    )
    results = map_query(
        example,
        method="integer_program",
        tee=False,
        solver="or_topas",
        solver_options=solver_options,
    )
    assert len(results.solutions) == 1
    assert results.solution.states == expected_states("abc_ranked_all_different_mn")
    assert results.solutions[0].states == expected_states("abc_ranked_all_different_mn")


@skipif_gurobi_not_available
@skipif_ortopas_not_available
def test_abc_ranked_all_different_mn_topas_gurobi_ask_2_solution():
    example = examples.abc_ranked_all_different_mn(family="pyomo")
    solver_options = dict(
        num_solutions=2,
        rel_opt_gap=None,
        abs_opt_gap=None,
        solver_options={},
        pool_manager=None,
        topas_method="gurobi_solution_pool",
    )
    results = map_query(
        example,
        method="integer_program",
        tee=False,
        solver="or_topas",
        solver_options=solver_options,
    )
    assert len(results.solutions) == 2
    assert results.solution.states == expected_states("abc_ranked_all_different_mn")
    assert results.solutions[0].states == expected_states("abc_ranked_all_different_mn")
    assert results.solutions[1].states == SECOND_BEST["abc_ranked_all_different_mn"]

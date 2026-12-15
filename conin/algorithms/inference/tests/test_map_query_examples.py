import functools
import os
import pyomo.opt
from conin.util import try_import
from conin.algorithms.inference.query import map_query
import conin.examples.markov_network
import conin.examples.bayesian_network
import conin.examples.hidden_markov_model
import conin.examples.dynamic_bayesian_network

with try_import() as pytoulbar2_available:
    import pytoulbar2  # noqa: F401

with try_import() as smoek_available:
    import smoek  # noqa: F401

import pytest

from conin.examples.tests.builders import build, example_cases
from conin.examples.tests.expected import EXPECTED, expected_states

# Check for available MIP solver
mip_solver = pyomo.opt.check_available_solvers("gurobi", "highs", "glpk")
mip_solver = mip_solver[0] if mip_solver else None

# Skip conditions
skipif_toulbar2_not_available = pytest.mark.skipif(
    not pytoulbar2_available, reason="pytoulbar2 not installed"
)
skipif_smoek_not_available = pytest.mark.skipif(
    not smoek_available, reason="smoek not installed"
)
skipif_no_mip_solver = pytest.mark.skipif(
    not mip_solver, reason="No mip solver installed"
)
skipif_gurobi_not_available = pytest.mark.skipif(
    not mip_solver or mip_solver != "gurobi", reason="Gurobi not installed"
)

# Test file paths
# The files that the tests write, relative to the working directory, which
# is a new tmp_path for each test (they used to be written next to this file,
# so tests running in parallel deleted each other's files).
testfile_uai = "test.uai"
testfile_lp = "test.lp"


@pytest.fixture(autouse=True)
def _in_tmp_path(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)


#
# DiscreteMarkovNetwork tests
#


@pytest.mark.parametrize(
    "method,write_file,options",
    [
        pytest.param(
            "toulbar2",
            testfile_uai,
            {},
            marks=skipif_toulbar2_not_available,
        ),
        pytest.param(
            "integer_program",
            testfile_lp,
            dict(solver=mip_solver),
            marks=skipif_no_mip_solver,
        ),
        pytest.param(
            "integer_program",
            testfile_lp,
            dict(solver=mip_solver, use_cut_generation=True),
            marks=skipif_gurobi_not_available,
        ),
        pytest.param(
            "variable_elimination",
            testfile_uai,
            {},
        ),
    ],
)
def test_ABC(method, write_file, options):
    example = conin.examples.markov_network.abc_mn()

    # Test without file writing
    kwargs = {"method": method}
    kwargs.update(options)
    results = map_query(example, **kwargs)
    assert results.solution.states == expected_states("abc_mn")
    assert hasattr(results, "solvetime") and type(results.solvetime) is float

    # Test with file writing
    if method == "integer_program":
        kwargs["write_lp_file"] = write_file
    else:
        kwargs["write_uai_file"] = write_file
    results = map_query(example, **kwargs)
    assert os.path.exists(write_file)
    os.remove(write_file)


#
# ConstrainedGraphicalModel tests
#


@pytest.mark.parametrize(
    "method,write_file,options,example_factory",
    [
        pytest.param(
            "toulbar2",
            testfile_uai,
            {},
            functools.partial(
                conin.examples.markov_network.abc_all_different_mn, family="toulbar2"
            ),
            marks=skipif_toulbar2_not_available,
        ),
        pytest.param(
            "toulbar2",
            testfile_uai,
            {},
            functools.partial(
                conin.examples.markov_network.abc_all_different_mn, family="smoek"
            ),
            marks=[skipif_toulbar2_not_available, skipif_smoek_not_available],
        ),
        pytest.param(
            "integer_program",
            testfile_lp,
            dict(solver=mip_solver),
            functools.partial(
                conin.examples.markov_network.abc_all_different_mn, family="pyomo"
            ),
            marks=skipif_no_mip_solver,
        ),
        pytest.param(
            "integer_program",
            testfile_lp,
            dict(solver=mip_solver, use_cut_generation=True),
            functools.partial(
                conin.examples.markov_network.abc_all_different_mn, family="pyomo"
            ),
            marks=skipif_gurobi_not_available,
        ),
        pytest.param(
            "integer_program",
            testfile_lp,
            dict(solver=mip_solver),
            functools.partial(
                conin.examples.markov_network.abc_all_different_mn, family="smoek"
            ),
            marks=[skipif_no_mip_solver, skipif_smoek_not_available],
        ),
        pytest.param(
            "variable_elimination",
            testfile_uai,
            {},
            functools.partial(
                conin.examples.markov_network.abc_all_different_mn,
                family="factor_oracle",
            ),
        ),
        pytest.param(
            "variable_elimination",
            testfile_uai,
            {},
            functools.partial(
                conin.examples.markov_network.abc_all_different_mn, family="smoek"
            ),
            marks=skipif_smoek_not_available,
        ),
    ],
)
def test_ABC_constrained(method, write_file, options, example_factory):
    example = example_factory()
    expected = expected_states(example_factory.func.__name__)

    # Test without file writing
    kwargs = {"method": method}
    kwargs.update(options)
    results = map_query(example, **kwargs)
    assert results.solution.states == expected
    assert hasattr(results, "solvetime") and type(results.solvetime) is float

    # Test with file writing
    if method == "integer_program":
        kwargs["write_lp_file"] = write_file
    else:
        kwargs["write_uai_file"] = write_file
    results = map_query(example, **kwargs)
    assert os.path.exists(write_file)
    os.remove(write_file)


def test_ABC2_constrained_oracle():
    """Additional test case only available for variable elimination."""
    example = conin.examples.markov_network.abc_ranked_all_different_mn(
        family="factor_oracle"
    )
    results = map_query(example, method="variable_elimination")
    assert results.solution.states == expected_states("abc_ranked_all_different_mn")
    assert hasattr(results, "solvetime") and type(results.solvetime) is float


#
# DiscreteBayesianNetwork tests
#


@pytest.mark.parametrize(
    "method,write_file,options",
    [
        pytest.param("toulbar2", testfile_uai, {}, marks=skipif_toulbar2_not_available),
        pytest.param(
            "integer_program",
            testfile_lp,
            dict(solver=mip_solver),
            marks=skipif_no_mip_solver,
        ),
        pytest.param(
            "integer_program",
            testfile_lp,
            dict(solver=mip_solver, use_cut_generation=True),
            marks=skipif_gurobi_not_available,
        ),
        pytest.param("variable_elimination", testfile_uai, {}),
    ],
)
def test_cancer1_BN(method, write_file, options):
    example = conin.examples.bayesian_network.cancer_bn()

    # Test without file writing
    kwargs = {"method": method}
    kwargs.update(options)
    results = map_query(example, **kwargs)
    assert results.solution.states == expected_states("cancer_bn")
    assert hasattr(results, "solvetime") and type(results.solvetime) is float

    # Test with file writing
    if method == "integer_program":
        kwargs["write_lp_file"] = write_file
    else:
        kwargs["write_uai_file"] = write_file
    results = map_query(example, **kwargs)
    assert os.path.exists(write_file)
    os.remove(write_file)


@pytest.mark.parametrize(
    "method,write_file,options",
    [
        pytest.param("toulbar2", testfile_uai, {}, marks=skipif_toulbar2_not_available),
        pytest.param(
            "integer_program",
            testfile_lp,
            dict(solver=mip_solver),
            marks=skipif_no_mip_solver,
        ),
        pytest.param(
            "integer_program",
            testfile_lp,
            dict(solver=mip_solver, use_cut_generation=True),
            marks=skipif_gurobi_not_available,
        ),
        pytest.param("variable_elimination", testfile_uai, {}),
    ],
)
def test_wide_BN(method, write_file, options):
    example = conin.examples.bayesian_network.wide_bn()

    # Test without file writing
    kwargs = {"method": method}
    kwargs.update(options)
    results = map_query(example, **kwargs)
    assert results.solution.states == expected_states("wide_bn")
    assert hasattr(results, "solvetime") and type(results.solvetime) is float

    # Test with file writing
    if method == "integer_program":
        kwargs["write_lp_file"] = write_file
    else:
        kwargs["write_uai_file"] = write_file
    results = map_query(example, **kwargs)
    assert os.path.exists(write_file)
    os.remove(write_file)


#
# ConstrainedBayesianNetwork tests
#


@pytest.mark.parametrize(
    "method,write_file,options,example_factory",
    [
        pytest.param(
            "toulbar2",
            testfile_uai,
            {},
            functools.partial(
                conin.examples.bayesian_network.cancer_dyspnoea_xray_differ_bn,
                family="toulbar2",
            ),
            marks=skipif_toulbar2_not_available,
        ),
        pytest.param(
            "toulbar2",
            testfile_uai,
            {},
            functools.partial(
                conin.examples.bayesian_network.cancer_dyspnoea_xray_differ_bn,
                family="smoek",
            ),
            marks=[skipif_toulbar2_not_available, skipif_smoek_not_available],
        ),
        pytest.param(
            "integer_program",
            testfile_lp,
            dict(solver=mip_solver),
            functools.partial(
                conin.examples.bayesian_network.cancer_dyspnoea_xray_differ_bn,
                family="pyomo",
            ),
            marks=skipif_no_mip_solver,
        ),
        pytest.param(
            "integer_program",
            testfile_lp,
            dict(solver=mip_solver, use_cut_generation=True),
            functools.partial(
                conin.examples.bayesian_network.cancer_dyspnoea_xray_differ_bn,
                family="pyomo",
            ),
            marks=skipif_gurobi_not_available,
        ),
        pytest.param(
            "integer_program",
            testfile_lp,
            dict(solver=mip_solver),
            functools.partial(
                conin.examples.bayesian_network.cancer_dyspnoea_xray_differ_bn,
                family="smoek",
            ),
            marks=[skipif_no_mip_solver, skipif_smoek_not_available],
        ),
        pytest.param(
            "variable_elimination",
            testfile_uai,
            {},
            functools.partial(
                conin.examples.bayesian_network.cancer_dyspnoea_xray_differ_bn,
                family="factor_oracle",
            ),
        ),
        pytest.param(
            "variable_elimination",
            testfile_uai,
            {},
            functools.partial(
                conin.examples.bayesian_network.cancer_dyspnoea_xray_differ_bn,
                family="smoek",
            ),
            marks=skipif_smoek_not_available,
        ),
    ],
)
def test_cancer1_BN_constrained(method, write_file, options, example_factory):
    example = example_factory()
    expected = expected_states(example_factory.func.__name__)

    # Test without file writing
    kwargs = {"method": method}
    kwargs.update(options)
    results = map_query(example, **kwargs)
    assert results.solution.states == expected
    assert hasattr(results, "solvetime") and type(results.solvetime) is float

    # Test with file writing
    if method == "integer_program":
        kwargs["write_lp_file"] = write_file
    else:
        kwargs["write_uai_file"] = write_file
    results = map_query(example, **kwargs)
    assert os.path.exists(write_file)
    os.remove(write_file)


@pytest.mark.parametrize(
    "method,write_file,options,example_factory",
    [
        pytest.param(
            "toulbar2",
            testfile_uai,
            {},
            functools.partial(
                conin.examples.bayesian_network.wide_last_two_not_both_one_bn,
                family="toulbar2",
            ),
            marks=skipif_toulbar2_not_available,
        ),
        pytest.param(
            "toulbar2",
            testfile_uai,
            {},
            functools.partial(
                conin.examples.bayesian_network.wide_last_two_not_both_one_bn,
                family="smoek",
            ),
            marks=[skipif_toulbar2_not_available, skipif_smoek_not_available],
        ),
        pytest.param(
            "integer_program",
            testfile_lp,
            dict(solver=mip_solver),
            functools.partial(
                conin.examples.bayesian_network.wide_last_two_not_both_one_bn,
                family="pyomo",
            ),
            marks=skipif_no_mip_solver,
        ),
        pytest.param(
            "integer_program",
            testfile_lp,
            dict(solver=mip_solver, use_cut_generation=True),
            functools.partial(
                conin.examples.bayesian_network.wide_last_two_not_both_one_bn,
                family="pyomo",
            ),
            marks=skipif_gurobi_not_available,
        ),
        pytest.param(
            "integer_program",
            testfile_lp,
            dict(solver=mip_solver),
            functools.partial(
                conin.examples.bayesian_network.wide_last_two_not_both_one_bn,
                family="smoek",
            ),
            marks=[skipif_no_mip_solver, skipif_smoek_not_available],
        ),
        pytest.param(
            "variable_elimination",
            testfile_uai,
            {},
            functools.partial(
                conin.examples.bayesian_network.wide_last_two_not_both_one_bn,
                family="factor_oracle",
            ),
        ),
        pytest.param(
            "variable_elimination",
            testfile_uai,
            {},
            functools.partial(
                conin.examples.bayesian_network.wide_last_two_not_both_one_bn,
                family="smoek",
            ),
            marks=skipif_smoek_not_available,
        ),
    ],
)
def test_wide_BN_constrained1(method, write_file, options, example_factory):
    example = example_factory()
    expected = expected_states(example_factory.func.__name__)

    # Test without file writing
    kwargs = {"method": method}
    kwargs.update(options)
    results = map_query(example, **kwargs)
    assert results.solution.states == expected
    assert hasattr(results, "solvetime") and type(results.solvetime) is float

    # Test with file writing
    if method == "integer_program":
        kwargs["write_lp_file"] = write_file
    else:
        kwargs["write_uai_file"] = write_file
    results = map_query(example, **kwargs)
    assert os.path.exists(write_file)
    os.remove(write_file)


@pytest.mark.parametrize(
    "method,write_file,options,example_factory",
    [
        pytest.param(
            "toulbar2",
            testfile_uai,
            {},
            functools.partial(
                conin.examples.bayesian_network.wide_no_adjacent_ones_bn,
                family="toulbar2",
            ),
            marks=skipif_toulbar2_not_available,
        ),
        pytest.param(
            "toulbar2",
            testfile_uai,
            {},
            functools.partial(
                conin.examples.bayesian_network.wide_no_adjacent_ones_bn, family="smoek"
            ),
            marks=[skipif_toulbar2_not_available, skipif_smoek_not_available],
        ),
        pytest.param(
            "integer_program",
            testfile_lp,
            dict(solver=mip_solver),
            functools.partial(
                conin.examples.bayesian_network.wide_no_adjacent_ones_bn, family="pyomo"
            ),
            marks=skipif_no_mip_solver,
        ),
        pytest.param(
            "integer_program",
            testfile_lp,
            dict(solver=mip_solver, use_cut_generation=True),
            functools.partial(
                conin.examples.bayesian_network.wide_no_adjacent_ones_bn, family="pyomo"
            ),
            marks=skipif_gurobi_not_available,
        ),
        pytest.param(
            "integer_program",
            testfile_lp,
            dict(solver=mip_solver),
            functools.partial(
                conin.examples.bayesian_network.wide_no_adjacent_ones_bn, family="smoek"
            ),
            marks=[skipif_no_mip_solver, skipif_smoek_not_available],
        ),
        pytest.param(
            "variable_elimination",
            testfile_uai,
            {},
            functools.partial(
                conin.examples.bayesian_network.wide_no_adjacent_ones_bn,
                family="factor_oracle",
            ),
        ),
        pytest.param(
            "variable_elimination",
            testfile_uai,
            {},
            functools.partial(
                conin.examples.bayesian_network.wide_no_adjacent_ones_bn, family="smoek"
            ),
            marks=skipif_smoek_not_available,
        ),
    ],
)
def test_wide_BN_constrained2(method, write_file, options, example_factory):
    example = example_factory()
    expected = expected_states(example_factory.func.__name__)

    # Test without file writing
    kwargs = {"method": method}
    kwargs.update(options)
    results = map_query(example, **kwargs)
    assert results.solution.states == expected
    assert hasattr(results, "solvetime") and type(results.solvetime) is float

    # Test with file writing
    if method == "integer_program":
        kwargs["write_lp_file"] = write_file
    else:
        kwargs["write_uai_file"] = write_file
    results = map_query(example, **kwargs)
    assert os.path.exists(write_file)
    os.remove(write_file)


#
# HiddenMarkovModel tests
#


@pytest.mark.parametrize(
    "method,write_file,options",
    [
        pytest.param("toulbar2", testfile_uai, {}, marks=skipif_toulbar2_not_available),
        pytest.param(
            "integer_program",
            testfile_lp,
            dict(solver=mip_solver),
            marks=skipif_no_mip_solver,
        ),
        pytest.param(
            "integer_program",
            testfile_lp,
            dict(solver=mip_solver, ip_formulation="markov_network"),
            marks=skipif_no_mip_solver,
        ),
        pytest.param(
            "integer_program",
            testfile_lp,
            dict(solver=mip_solver, ip_formulation="network_flow"),
            marks=skipif_no_mip_solver,
        ),
        pytest.param(
            "integer_program",
            testfile_lp,
            dict(solver=mip_solver, use_cut_generation=True),
            marks=skipif_gurobi_not_available,
        ),
        pytest.param(
            "variable_elimination",
            testfile_uai,
            {},
        ),
        pytest.param("viterbi", None, {}),
        pytest.param("a_star", None, {}),
    ],
)
def test0_hmm1(method, write_file, options):
    pgm = conin.examples.hidden_markov_model.sticky_hmm()
    observed = ["o0", "o0", "o1", "o0", "o0"]

    # Test without file writing
    kwargs = {"method": method, "evidence": observed}
    kwargs.update(options)
    results = map_query(pgm, **kwargs)
    assert results.solution.states == ["h0", "h0", "h0", "h0", "h0"]
    assert hasattr(results, "solvetime") and type(results.solvetime) is float

    # Test with file writing (only for default ip_formulation to avoid
    # redundancy; viterbi and a_star write no files)
    if write_file is not None and options.get("ip_formulation", None) is None:
        if method == "integer_program":
            kwargs["write_lp_file"] = write_file
        else:
            kwargs["write_uai_file"] = write_file
        results = map_query(pgm, **kwargs)
        assert os.path.exists(write_file)
        os.remove(write_file)


@pytest.mark.parametrize(
    "method,options",
    [
        pytest.param("toulbar2", {}, marks=skipif_toulbar2_not_available),
        pytest.param(
            "integer_program", dict(solver=mip_solver), marks=skipif_no_mip_solver
        ),
        pytest.param(
            "integer_program",
            dict(solver=mip_solver, ip_formulation="markov_network"),
            marks=skipif_no_mip_solver,
        ),
        pytest.param(
            "integer_program",
            dict(solver=mip_solver, ip_formulation="network_flow"),
            marks=skipif_no_mip_solver,
        ),
        pytest.param(
            "integer_program",
            dict(solver=mip_solver, use_cut_generation=True),
            marks=skipif_gurobi_not_available,
        ),
        pytest.param("variable_elimination", {}),
        pytest.param("viterbi", {}),
        pytest.param("a_star", {}),
    ],
)
def test1_hmm1(method, options):
    pgm = conin.examples.hidden_markov_model.sticky_hmm()
    observed = ["o0", "o1", "o1", "o1", "o1"]

    kwargs = {"method": method, "evidence": observed}
    kwargs.update(options)
    results = map_query(pgm, **kwargs)
    assert results.solution.states == ["h1", "h1", "h1", "h1", "h1"]


@pytest.mark.parametrize(
    "method,options",
    [
        pytest.param("toulbar2", {}, marks=skipif_toulbar2_not_available),
        pytest.param(
            "integer_program", dict(solver=mip_solver), marks=skipif_no_mip_solver
        ),
        pytest.param("variable_elimination", {}),
        pytest.param("viterbi", {}),
        pytest.param("a_star", {}),
    ],
)
def test2_hmm1(method, options):
    pgm = conin.examples.hidden_markov_model.sticky_hmm()
    observed = {0: "o0", 1: "o0", 2: "o1", 3: "o0", 4: "o0"}

    kwargs = {"method": method, "evidence": observed}
    kwargs.update(options)
    results = map_query(pgm, **kwargs)
    assert results.solution.states == {
        0: "h0",
        1: "h0",
        2: "h0",
        3: "h0",
        4: "h0",
    }


@pytest.mark.parametrize(
    "method,options",
    [
        pytest.param("toulbar2", {}, marks=skipif_toulbar2_not_available),
        pytest.param(
            "integer_program", dict(solver=mip_solver), marks=skipif_no_mip_solver
        ),
        pytest.param("variable_elimination", {}),
        pytest.param("viterbi", {}),
        pytest.param("a_star", {}),
    ],
)
def test3_hmm1(method, options):
    pgm = conin.examples.hidden_markov_model.sticky_hmm()
    observed = {0: "o0", 1: "o1", 2: "o1", 3: "o1", 4: "o1"}

    kwargs = {"method": method, "evidence": observed}
    kwargs.update(options)
    results = map_query(pgm, **kwargs)
    assert results.solution.states == {
        0: "h1",
        1: "h1",
        2: "h1",
        3: "h1",
        4: "h1",
    }


#
# ConstrainedGraphicalModel tests
#


@pytest.mark.parametrize(
    "method,write_file,options,pgm_factory",
    [
        pytest.param(
            "toulbar2",
            testfile_uai,
            {},
            functools.partial(
                conin.examples.hidden_markov_model.sticky_h0_count_hmm,
                family="toulbar2",
            ),
            marks=skipif_toulbar2_not_available,
        ),
        pytest.param(
            "toulbar2",
            testfile_uai,
            {},
            functools.partial(
                conin.examples.hidden_markov_model.sticky_h0_count_hmm, family="smoek"
            ),
            marks=[skipif_toulbar2_not_available, skipif_smoek_not_available],
        ),
        pytest.param(
            "integer_program",
            testfile_lp,
            dict(solver=mip_solver),
            functools.partial(
                conin.examples.hidden_markov_model.sticky_h0_count_hmm, family="pyomo"
            ),
            marks=skipif_no_mip_solver,
        ),
        pytest.param(
            "integer_program",
            testfile_lp,
            dict(solver=mip_solver, ip_formulation="markov_network"),
            functools.partial(
                conin.examples.hidden_markov_model.sticky_h0_count_hmm, family="pyomo"
            ),
            marks=skipif_no_mip_solver,
        ),
        pytest.param(
            "integer_program",
            testfile_lp,
            dict(solver=mip_solver, ip_formulation="network_flow"),
            functools.partial(
                conin.examples.hidden_markov_model.sticky_h0_count_hmm, family="pyomo"
            ),
            marks=skipif_no_mip_solver,
        ),
        pytest.param(
            "integer_program",
            testfile_lp,
            dict(solver=mip_solver, use_cut_generation=True),
            functools.partial(
                conin.examples.hidden_markov_model.sticky_h0_count_hmm, family="pyomo"
            ),
            marks=skipif_gurobi_not_available,
        ),
        pytest.param(
            "integer_program",
            testfile_lp,
            dict(solver=mip_solver),
            functools.partial(
                conin.examples.hidden_markov_model.sticky_h0_count_hmm, family="smoek"
            ),
            marks=[skipif_no_mip_solver, skipif_smoek_not_available],
        ),
        pytest.param(
            "variable_elimination",
            testfile_uai,
            {},
            functools.partial(
                conin.examples.hidden_markov_model.sticky_h0_count_hmm,
                family="factor_oracle",
            ),
        ),
        pytest.param(
            "variable_elimination",
            testfile_uai,
            {},
            functools.partial(
                conin.examples.hidden_markov_model.sticky_h0_count_hmm, family="smoek"
            ),
            marks=skipif_smoek_not_available,
        ),
        pytest.param(
            "a_star",
            None,
            {},
            functools.partial(
                conin.examples.hidden_markov_model.sticky_h0_count_hmm, family="oracle"
            ),
        ),
    ],
)
def test0_chmm1(method, write_file, options, pgm_factory):
    pgm = pgm_factory()
    observed = ["o0"] * 15

    # Test without file writing
    kwargs = {"method": method, "evidence": observed}
    kwargs.update(options)
    results = map_query(pgm, **kwargs)
    assert results.solution.states == [
        "h1",
        "h1",
        "h1",
        "h0",
        "h0",
        "h0",
        "h0",
        "h0",
        "h0",
        "h0",
        "h0",
        "h0",
        "h0",
        "h0",
        "h0",
    ]
    assert hasattr(results, "solvetime") and type(results.solvetime) is float

    # Test with file writing (only for default ip_formulation to avoid
    # redundancy; a_star writes no files)
    if write_file is not None and options.get("ip_formulation", None) is None:
        if method == "integer_program":
            kwargs["write_lp_file"] = write_file
        else:
            kwargs["write_uai_file"] = write_file
        results = map_query(pgm, **kwargs)
        assert os.path.exists(write_file)
        os.remove(write_file)


@pytest.mark.parametrize(
    "method,options,pgm_factory",
    [
        pytest.param(
            "toulbar2",
            {},
            functools.partial(
                conin.examples.hidden_markov_model.sticky_h0_count_hmm,
                family="toulbar2",
            ),
            marks=skipif_toulbar2_not_available,
        ),
        pytest.param(
            "toulbar2",
            {},
            functools.partial(
                conin.examples.hidden_markov_model.sticky_h0_count_hmm, family="smoek"
            ),
            marks=[skipif_toulbar2_not_available, skipif_smoek_not_available],
        ),
        pytest.param(
            "integer_program",
            dict(solver=mip_solver),
            functools.partial(
                conin.examples.hidden_markov_model.sticky_h0_count_hmm, family="pyomo"
            ),
            marks=skipif_no_mip_solver,
        ),
        pytest.param(
            "integer_program",
            dict(solver=mip_solver, ip_formulation="markov_network"),
            functools.partial(
                conin.examples.hidden_markov_model.sticky_h0_count_hmm, family="pyomo"
            ),
            marks=skipif_no_mip_solver,
        ),
        pytest.param(
            "integer_program",
            dict(solver=mip_solver, ip_formulation="network_flow"),
            functools.partial(
                conin.examples.hidden_markov_model.sticky_h0_count_hmm, family="pyomo"
            ),
            marks=skipif_no_mip_solver,
        ),
        pytest.param(
            "integer_program",
            dict(solver=mip_solver, use_cut_generation=True),
            functools.partial(
                conin.examples.hidden_markov_model.sticky_h0_count_hmm, family="pyomo"
            ),
            marks=skipif_gurobi_not_available,
        ),
        pytest.param(
            "integer_program",
            dict(solver=mip_solver),
            functools.partial(
                conin.examples.hidden_markov_model.sticky_h0_count_hmm, family="smoek"
            ),
            marks=[skipif_no_mip_solver, skipif_smoek_not_available],
        ),
        pytest.param(
            "variable_elimination",
            {},
            functools.partial(
                conin.examples.hidden_markov_model.sticky_h0_count_hmm,
                family="factor_oracle",
            ),
        ),
        pytest.param(
            "variable_elimination",
            {},
            functools.partial(
                conin.examples.hidden_markov_model.sticky_h0_count_hmm, family="smoek"
            ),
            marks=skipif_smoek_not_available,
        ),
        pytest.param(
            "a_star",
            {},
            functools.partial(
                conin.examples.hidden_markov_model.sticky_h0_count_hmm, family="oracle"
            ),
        ),
    ],
)
def test1_chmm1(method, options, pgm_factory):
    pgm = pgm_factory()
    observed = ["o0"] + ["o1"] * 14

    kwargs = {"method": method, "evidence": observed}
    kwargs.update(options)
    results = map_query(pgm, **kwargs)
    assert results.solution.states == [
        "h0",
        "h0",
        "h0",
        "h0",
        "h0",
        "h0",
        "h0",
        "h0",
        "h0",
        "h0",
        "h1",
        "h1",
        "h1",
        "h1",
        "h1",
    ]


@pytest.mark.parametrize(
    "method,options,pgm_factory",
    [
        pytest.param(
            "toulbar2",
            {},
            functools.partial(
                conin.examples.hidden_markov_model.sticky_h0_count_hmm,
                family="toulbar2",
            ),
            marks=skipif_toulbar2_not_available,
        ),
        pytest.param(
            "toulbar2",
            {},
            functools.partial(
                conin.examples.hidden_markov_model.sticky_h0_count_hmm, family="smoek"
            ),
            marks=[skipif_toulbar2_not_available, skipif_smoek_not_available],
        ),
        pytest.param(
            "integer_program",
            dict(solver=mip_solver),
            functools.partial(
                conin.examples.hidden_markov_model.sticky_h0_count_hmm, family="pyomo"
            ),
            marks=skipif_no_mip_solver,
        ),
        pytest.param(
            "integer_program",
            dict(solver=mip_solver, use_cut_generation=True),
            functools.partial(
                conin.examples.hidden_markov_model.sticky_h0_count_hmm, family="pyomo"
            ),
            marks=skipif_gurobi_not_available,
        ),
        pytest.param(
            "integer_program",
            dict(solver=mip_solver),
            functools.partial(
                conin.examples.hidden_markov_model.sticky_h0_count_hmm, family="smoek"
            ),
            marks=[skipif_no_mip_solver, skipif_smoek_not_available],
        ),
        pytest.param(
            "variable_elimination",
            {},
            functools.partial(
                conin.examples.hidden_markov_model.sticky_h0_count_hmm,
                family="factor_oracle",
            ),
        ),
        pytest.param(
            "variable_elimination",
            {},
            functools.partial(
                conin.examples.hidden_markov_model.sticky_h0_count_hmm, family="smoek"
            ),
            marks=skipif_smoek_not_available,
        ),
        pytest.param(
            "a_star",
            {},
            functools.partial(
                conin.examples.hidden_markov_model.sticky_h0_count_hmm, family="oracle"
            ),
        ),
    ],
)
def test2_chmm1(method, options, pgm_factory):
    pgm = pgm_factory()
    observed = {i: "o0" for i in range(15)}

    kwargs = {"method": method, "evidence": observed}
    kwargs.update(options)
    results = map_query(pgm, **kwargs)
    assert results.solution.states == {
        0: "h1",
        1: "h1",
        2: "h1",
        3: "h0",
        4: "h0",
        5: "h0",
        6: "h0",
        7: "h0",
        8: "h0",
        9: "h0",
        10: "h0",
        11: "h0",
        12: "h0",
        13: "h0",
        14: "h0",
    }


@pytest.mark.parametrize(
    "method,options,pgm_factory",
    [
        pytest.param(
            "toulbar2",
            {},
            functools.partial(
                conin.examples.hidden_markov_model.sticky_h0_count_hmm,
                family="toulbar2",
            ),
            marks=skipif_toulbar2_not_available,
        ),
        pytest.param(
            "toulbar2",
            {},
            functools.partial(
                conin.examples.hidden_markov_model.sticky_h0_count_hmm, family="smoek"
            ),
            marks=[skipif_toulbar2_not_available, skipif_smoek_not_available],
        ),
        pytest.param(
            "integer_program",
            dict(solver=mip_solver),
            functools.partial(
                conin.examples.hidden_markov_model.sticky_h0_count_hmm, family="pyomo"
            ),
            marks=skipif_no_mip_solver,
        ),
        pytest.param(
            "integer_program",
            dict(solver=mip_solver),
            functools.partial(
                conin.examples.hidden_markov_model.sticky_h0_count_hmm, family="smoek"
            ),
            marks=[skipif_no_mip_solver, skipif_smoek_not_available],
        ),
        pytest.param(
            "variable_elimination",
            {},
            functools.partial(
                conin.examples.hidden_markov_model.sticky_h0_count_hmm,
                family="factor_oracle",
            ),
        ),
        pytest.param(
            "variable_elimination",
            {},
            functools.partial(
                conin.examples.hidden_markov_model.sticky_h0_count_hmm, family="smoek"
            ),
            marks=skipif_smoek_not_available,
        ),
        pytest.param(
            "a_star",
            {},
            functools.partial(
                conin.examples.hidden_markov_model.sticky_h0_count_hmm, family="oracle"
            ),
        ),
    ],
)
def test3_chmm1(method, options, pgm_factory):
    pgm = pgm_factory()
    observed = {0: "o0"}
    for i in range(14):
        observed[i + 1] = "o1"

    kwargs = {"method": method, "evidence": observed}
    kwargs.update(options)
    results = map_query(pgm, **kwargs)
    assert results.solution.states == {
        0: "h0",
        1: "h0",
        2: "h0",
        3: "h0",
        4: "h0",
        5: "h0",
        6: "h0",
        7: "h0",
        8: "h0",
        9: "h0",
        10: "h1",
        11: "h1",
        12: "h1",
        13: "h1",
        14: "h1",
    }


#
# DynamicBayesianNetwork tests
#

weather_evidence = {
    ("O", 0): "Wet",
    ("O", 1): "Wet",
    ("O", 2): "Dry",
    ("O", 3): "Dry",
    ("O", 4): "Dry",
    ("H", 0): "Medium",
    ("H", 1): "Medium",
    ("H", 2): "Medium",
    ("H", 3): "Medium",
    ("H", 4): "Medium",
}

q_unconstrained = {
    ("H", 0): "Medium",
    ("H", 1): "Medium",
    ("H", 2): "Medium",
    ("H", 3): "Medium",
    ("H", 4): "Medium",
    ("O", 0): "Wet",
    ("O", 1): "Wet",
    ("O", 2): "Dry",
    ("O", 3): "Dry",
    ("O", 4): "Dry",
    ("T", 0): "Hot",
    ("T", 1): "Hot",
    ("T", 2): "Mild",
    ("T", 3): "Hot",
    ("T", 4): "Hot",
    ("W", 0): "Cloudy",
    ("W", 1): "Rainy",
    ("W", 2): "Sunny",
    ("W", 3): "Sunny",
    ("W", 4): "Sunny",
}

q_constrained = {
    ("H", 0): "Medium",
    ("H", 1): "Medium",
    ("H", 2): "Medium",
    ("H", 3): "Medium",
    ("H", 4): "Medium",
    ("O", 0): "Wet",
    ("O", 1): "Wet",
    ("O", 2): "Dry",
    ("O", 3): "Dry",
    ("O", 4): "Dry",
    ("T", 0): "Hot",
    ("T", 1): "Mild",
    ("T", 2): "Cold",
    ("T", 3): "Hot",
    ("T", 4): "Hot",
    ("W", 0): "Rainy",
    ("W", 1): "Rainy",
    ("W", 2): "Sunny",
    ("W", 3): "Sunny",
    ("W", 4): "Sunny",
}


@pytest.mark.parametrize(
    "method,options,write_file",
    [
        pytest.param("toulbar2", {}, testfile_uai, marks=skipif_toulbar2_not_available),
        pytest.param(
            "integer_program",
            dict(solver=mip_solver),
            testfile_lp,
            marks=skipif_no_mip_solver,
        ),
        pytest.param(
            "integer_program",
            dict(solver=mip_solver, use_cut_generation=True),
            testfile_lp,
            marks=skipif_gurobi_not_available,
        ),
        pytest.param("variable_elimination", {}, testfile_uai),
    ],
)
def test_DPGM_weather(method, options, write_file):
    example = conin.examples.dynamic_bayesian_network.weather_dbn()

    # Test without evidence
    kwargs = {"method": method, "stop": 4}
    kwargs.update(options)
    results = map_query(example, **kwargs)
    assert results.solution.states == expected_states("weather_dbn")
    assert hasattr(results, "solvetime") and type(results.solvetime) is float

    # Test with evidence
    kwargs["evidence"] = weather_evidence
    kwargs["solution_with_evidence"] = True
    results = map_query(example, **kwargs)
    assert q_unconstrained == results.solution.states

    # Test with file writing
    kwargs = {"method": method, "stop": 4}
    kwargs.update(options)
    if method == "integer_program":
        kwargs["write_lp_file"] = write_file
    else:
        kwargs["write_uai_file"] = write_file
    results = map_query(example, **kwargs)
    assert os.path.exists(write_file)
    os.remove(write_file)


#
# ConstrainedDynamicBayesianNetwork tests
#


@pytest.mark.parametrize(
    "method,options,write_file,example_factory",
    [
        pytest.param(
            "toulbar2",
            {},
            testfile_uai,
            functools.partial(
                conin.examples.dynamic_bayesian_network.weather_two_rainy_dbn,
                family="toulbar2",
            ),
            marks=skipif_toulbar2_not_available,
        ),
        pytest.param(
            "toulbar2",
            {},
            testfile_uai,
            functools.partial(
                conin.examples.dynamic_bayesian_network.weather_two_rainy_dbn,
                family="smoek",
            ),
            marks=[skipif_toulbar2_not_available, skipif_smoek_not_available],
        ),
        pytest.param(
            "integer_program",
            dict(solver=mip_solver),
            testfile_lp,
            functools.partial(
                conin.examples.dynamic_bayesian_network.weather_two_rainy_dbn,
                family="pyomo",
            ),
            marks=skipif_no_mip_solver,
        ),
        pytest.param(
            "integer_program",
            dict(solver=mip_solver, use_cut_generation=True),
            testfile_lp,
            functools.partial(
                conin.examples.dynamic_bayesian_network.weather_two_rainy_dbn,
                family="pyomo",
            ),
            marks=skipif_gurobi_not_available,
        ),
        pytest.param(
            "integer_program",
            dict(solver=mip_solver),
            testfile_lp,
            functools.partial(
                conin.examples.dynamic_bayesian_network.weather_two_rainy_dbn,
                family="smoek",
            ),
            marks=[skipif_no_mip_solver, skipif_smoek_not_available],
        ),
        pytest.param(
            "variable_elimination",
            {},
            testfile_uai,
            functools.partial(
                conin.examples.dynamic_bayesian_network.weather_two_rainy_dbn,
                family="factor_oracle",
            ),
        ),
    ],
)
def test_DPGM_weather_constrained(method, options, write_file, example_factory):
    example = example_factory()
    expected = expected_states(example_factory.func.__name__)

    # Test without evidence
    kwargs = {"method": method, "stop": 4}
    kwargs.update(options)
    results = map_query(example, **kwargs)
    assert results.solution.states == expected
    assert hasattr(results, "solvetime") and type(results.solvetime) is float

    # Test with evidence
    kwargs["evidence"] = weather_evidence
    kwargs["solution_with_evidence"] = True
    results = map_query(example, **kwargs)
    assert q_constrained == results.solution.states

    # Test with file writing
    kwargs = {"method": method, "stop": 4}
    kwargs.update(options)
    if method == "integer_program":
        kwargs["write_lp_file"] = write_file
    else:
        kwargs["write_uai_file"] = write_file
    results = map_query(example, **kwargs)
    assert os.path.exists(write_file)
    os.remove(write_file)


#
# Every example solves to the solution its docstring gives, in every family
#

#: The method that solves each constraint family (None: unconstrained).
METHOD = {
    None: "variable_elimination",
    "pyomo": "integer_program",
    "smoek": "integer_program",
    "toulbar2": "toulbar2",
    "factor_oracle": "variable_elimination",
    "oracle": "a_star",
    "recursive": "a_star",
}


def test_every_example_has_an_expected_solution():
    names = {p.values[0].__name__ for p in example_cases()}
    assert names == set(EXPECTED)


@pytest.mark.parametrize("builder,family", example_cases())
def test_example_solution(builder, family):
    model = build(builder, family)
    kwargs, expected = EXPECTED[builder.__name__]
    method = METHOD[family]
    if method == "integer_program":
        if not mip_solver:
            pytest.skip("No mip solver installed")
        kwargs = dict(kwargs, solver=mip_solver)
    if method == "toulbar2" and not pytoulbar2_available:
        pytest.skip("pytoulbar2 not installed")
    results = map_query(model, method=method, **kwargs)
    assert results.solution.states == expected

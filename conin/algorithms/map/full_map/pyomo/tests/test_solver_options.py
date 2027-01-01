"""The ``solver_options``, ``solver_output``, ``num_solutions`` and ``topas_method`` reach the solvers.

``solver_options`` are passed as they are, and may not set what CONIN sets
(``num_solutions``, ``tee`` (from ``solver_output``) and ``topas_method`` for or_topas, the cut
parameters for gurobi). or_topas is an optional dependency, so these tests replace it with a stub that records the
options it gets and then stops the solve.  Both or_topas paths go through
:func:`~conin.algorithms.map.full_map.pyomo.solve.solve_with_or_topas`, so the
stub replaces or_topas in its module.
"""

import functools
import importlib
import re
import types

import pyomo.environ as pyo

import pytest

import conin.examples.hidden_markov_model as hex_
import conin.examples.markov_network as mex
from conin.algorithms.map.full_map import fmap_query
from conin.util.progress import messages
from conin.exceptions import InvalidInputError

solve_module = importlib.import_module("conin.algorithms.map.full_map.pyomo.solve")
network_flow_module = importlib.import_module(
    "conin.algorithms.map.full_map.pyomo.hmm_network_flow"
)


class _Stop(Exception):
    pass


def _stub_aos(calls):
    def record(method):
        def run(model, **options):
            calls.append((method, options))
            raise _Stop()

        return run

    return types.SimpleNamespace(
        enumerate_binary_solutions=record("balas"),
        gurobi_generate_solutions=record("gurobi_solution_pool"),
    )


def _solve_mn(solver_options, solver_output=False, **options):
    return fmap_query(
        mex.abc_mn(),
        method="integer_program",
        solver="or_topas",
        solver_options=solver_options,
        solver_output=solver_output,
        **options,
    )


def _solve_network_flow(solver_options, solver_output=False, **options):
    chmm = hex_.sticky_h0_count_hmm(family="pyomo")
    fmap_query(
        chmm,
        method="integer_program",
        ip_formulation="network_flow",
        evidence=["o0"] * 5,
        solver="or_topas",
        solver_options=solver_options,
        solver_output=solver_output,
        **options,
    )


SOLVES = pytest.mark.parametrize(
    "solve",
    [_solve_mn, _solve_network_flow],
    ids=["markov_network", "network_flow"],
)


def _stub_or_topas(monkeypatch, calls):
    monkeypatch.setattr(solve_module, "or_topas_available", True)
    monkeypatch.setattr(solve_module, "aos", _stub_aos(calls), raising=False)


@SOLVES
def test_or_topas_gets_the_options(monkeypatch, solve):
    calls = []
    _stub_or_topas(monkeypatch, calls)
    solver_options = {"rel_opt_gap": 0.1}
    for _ in range(2):
        with pytest.raises(_Stop):
            solve(solver_options, num_solutions=3, topas_method="gurobi_solution_pool")
    assert solver_options == {"rel_opt_gap": 0.1}
    assert (
        calls
        == [
            (
                "gurobi_solution_pool",
                {"num_solutions": 3, "tee": False, "rel_opt_gap": 0.1},
            )
        ]
        * 2
    )


@SOLVES
def test_or_topas_without_options_finds_one_solution_with_balas(monkeypatch, solve):
    calls = []
    _stub_or_topas(monkeypatch, calls)
    with pytest.raises(_Stop):
        solve({})
    assert calls == [("balas", {"num_solutions": 1, "tee": False})]


@SOLVES
@pytest.mark.parametrize("key", ["num_solutions", "tee", "topas_method"])
def test_or_topas_solver_options_may_not_set_conin_options(monkeypatch, solve, key):
    # They were in solver_options before CONIN had these options.
    _stub_or_topas(monkeypatch, [])
    option = "solver_output" if key == "tee" else key
    with pytest.raises(
        InvalidInputError, match=f"sets '{key}'.* use the option {option}="
    ):
        solve({key: "balas" if key == "topas_method" else 2})


@pytest.mark.parametrize(
    "solve",
    [
        lambda: fmap_query(
            mex.abc_mn(), method="integer_program", solver="glpk", num_solutions=2
        ),
        lambda: fmap_query(
            hex_.sticky_h0_count_hmm(family="pyomo"),
            method="integer_program",
            ip_formulation="network_flow",
            evidence=["o0"],
            solver="glpk",
            num_solutions=2,
        ),
    ],
    ids=["markov_network", "network_flow"],
)
def test_several_solutions_need_or_topas(solve):
    with pytest.raises(
        InvalidInputError, match="num_solutions=2 needs solver='or_topas'"
    ):
        solve()


@pytest.mark.parametrize(
    "solver_options, cut_options, match",
    [
        ({"LazyConstraints": 0}, {}, "'LazyConstraints'.* use_cut_generation="),
        ({"lazyconstraints": 0}, {}, "'lazyconstraints'"),
        ({"PRECRUSH": 0}, {"c5_user_cuts": True}, "'PRECRUSH'.* c5_user_cuts="),
    ],
)
def test_gurobi_solver_options_may_not_undo_the_cut_parameters(
    solver_options, cut_options, match
):
    # The parameters are compared without case, as Gurobi does.
    with pytest.raises(InvalidInputError, match=match):
        fmap_query(
            mex.abc_mn(),
            method="integer_program",
            solver="gurobi",
            use_cut_generation=True,
            solver_options=solver_options,
            **cut_options,
        )


def test_check_solver_options_allows_the_value_conin_sets():
    check = solve_module.check_solver_options
    check("gurobi", {"lazyconstraints": 1, "PreCrush": 0}, {"LazyConstraints": 1})
    check("glpk", {"num_solutions": 2}, {})
    with pytest.raises(InvalidInputError):
        check("gurobi", {"LAZYCONSTRAINTS": 0}, {"LazyConstraints": 1})


@SOLVES
@pytest.mark.parametrize("topas_method", ["balas", "gurobi_solution_pool"])
@pytest.mark.parametrize("solver_output", [False, True])
def test_or_topas_gets_tee(monkeypatch, solve, topas_method, solver_output):
    # The network-flow path never passed tee, and balas never got it.
    calls = []
    _stub_or_topas(monkeypatch, calls)
    with pytest.raises(_Stop):
        solve({}, solver_output=solver_output, topas_method=topas_method)
    assert calls == [(topas_method, {"num_solutions": 1, "tee": solver_output})]


@pytest.mark.skipif(
    not pyo.SolverFactory("glpk").available(exception_flag=False),
    reason="glpk not installed",
)
@pytest.mark.parametrize(
    "make",
    [hex_.sticky_hmm, functools.partial(hex_.sticky_h0_count_hmm, family="pyomo")],
    ids=["lp", "ip"],
)
def test_network_flow_solver_options_reach_the_solver(monkeypatch, make):
    # They were ignored for every solver except or_topas.
    solvers = []
    factory = pyo.SolverFactory

    def recording_factory(name):
        opt = factory(name)
        solvers.append(opt)
        return opt

    monkeypatch.setattr(network_flow_module.pyo, "SolverFactory", recording_factory)
    results = fmap_query(
        make(),
        method="integer_program",
        ip_formulation="network_flow",
        evidence=["o0"] * 12,
        solver="glpk",
        solver_options={"tmlim": 100},
    )
    assert results.solution is not None
    assert [dict(opt.options) for opt in solvers] == [{"tmlim": 100}]


@pytest.mark.skipif(
    not pyo.SolverFactory("glpk").available(exception_flag=False),
    reason="glpk not installed",
)
@pytest.mark.parametrize("solver_output", [False, True])
@pytest.mark.parametrize(
    "module, make, options",
    [
        (solve_module, mex.abc_mn, {}),
        (
            solve_module,
            hex_.sticky_hmm,
            dict(ip_formulation="strictly_feasible", evidence=["o0"] * 3),
        ),
        (
            network_flow_module,
            hex_.sticky_hmm,
            dict(ip_formulation="network_flow", evidence=["o0"] * 3),
        ),
        (
            network_flow_module,
            functools.partial(hex_.sticky_h0_count_hmm, family="pyomo"),
            dict(ip_formulation="network_flow", evidence=["o0"] * 12),
        ),
    ],
    ids=["markov_network", "strictly_feasible", "network_flow_lp", "network_flow_ip"],
)
def test_solver_output_is_the_solvers_tee(
    monkeypatch, module, make, options, solver_output
):
    # The factor formulations took tee and network flow quiet (= not tee).
    tees = []
    solve = module.solve_model

    def recording_solve(opt, model, *, tee=False):
        tees.append(tee)
        return solve(opt, model, tee=tee)

    monkeypatch.setattr(module, "solve_model", recording_solve)
    results = fmap_query(
        make(),
        method="integer_program",
        solver="glpk",
        solver_output=solver_output,
        **options,
    )
    assert results.solution is not None
    assert tees == [solver_output]


@pytest.mark.skipif(
    not pyo.SolverFactory("glpk").available(exception_flag=False),
    reason="glpk not installed",
)
@pytest.mark.parametrize(
    "make",
    [hex_.sticky_hmm, functools.partial(hex_.sticky_h0_count_hmm, family="pyomo")],
    ids=["lp", "ip"],
)
def test_network_flow_progress(make, capsys):
    options = dict(
        method="integer_program",
        ip_formulation="network_flow",
        evidence=["o0"] * 12,
        solver="glpk",
    )
    quiet = fmap_query(make(), **options)
    assert capsys.readouterr().out == ""
    results = fmap_query(make(), progress=True, **options)
    lines = messages(capsys.readouterr().out)
    assert lines[1] == "Building the network-flow model"
    assert re.fullmatch(r"Built: \d+ variables, \d+ constraints", lines[2])
    assert lines[3:] == [
        "Solving with glpk",
        "Solved: optimal",
        "Done: optimal, 1 solution",
    ]
    assert results.solutions == quiet.solutions


@SOLVES
def test_or_topas_progress(monkeypatch, solve, capsys):
    # The first solve fails (no solution): the progress lines around the
    # or_topas call still print.
    error = Exception(
        "No-good cut analysis cannot be applied, SolverStatus = error, "
        "TerminationCondition = infeasible"
    )
    monkeypatch.setattr(solve_module, "or_topas_available", True)
    monkeypatch.setattr(solve_module, "aos", _raising_aos(error), raising=False)
    solve({}, progress=True)
    lines = messages(capsys.readouterr().out)
    assert lines[-3:] == [
        "Solving with or_topas (balas, 1 solution)",
        "Solved: infeasible_or_zero_probability",
        "Done: infeasible_or_zero_probability, 0 solutions",
    ]


def _raising_aos(error):
    def run(model, **options):
        raise error

    return types.SimpleNamespace(enumerate_binary_solutions=run)


@pytest.mark.parametrize(
    "error, expected, match",
    [
        # What or_topas 1.0 raises when its first solve is not optimal.
        (
            Exception(
                "No-good cut analysis cannot be applied, SolverStatus = error, "
                "TerminationCondition = infeasible"
            ),
            "infeasible_or_zero_probability",
            None,
        ),
        (
            Exception(
                "No-good cut analysis cannot be applied, SolverStatus = aborted, "
                "TerminationCondition = maxTimeLimit"
            ),
            "solver_error",
            "The 'or_topas' solver failed: .* maxTimeLimit",
        ),
        # Other errors are not translated.
        (Exception("something else"), Exception, "something else"),
        (ValueError("bad option"), ValueError, "bad option"),
    ],
)
def test_or_topas_errors(monkeypatch, error, expected, match):
    monkeypatch.setattr(solve_module, "or_topas_available", True)
    monkeypatch.setattr(solve_module, "aos", _raising_aos(error), raising=False)
    if isinstance(expected, str):
        # A failed first solve is a result, not an exception.
        results = _solve_mn({})
        assert results.solutions == ()
        assert results.termination_condition == expected
        if match is not None:
            assert re.search(match, results.termination_message)
        return
    with pytest.raises(expected, match=match) as excinfo:
        _solve_mn({})
    assert excinfo.value is error

from conin.config import default_mip_solver
from conin.util import try_import
from conin.algorithms.full_map.query import fmap_query
import conin.examples.markov_network
import conin.examples.bayesian_network
import conin.examples.hidden_markov_model
import conin.examples.dynamic_bayesian_network

with try_import() as pytoulbar2_available:
    import pytoulbar2  # noqa: F401

with try_import() as smoek_available:
    import smoek  # noqa: F401

import pytest

from conin.examples import families
from conin.examples.tests.builders import (
    build,
    example_cases,
    skip_if_too_big_for_solver,
)
from conin.algorithms.full_map.results import has_no_solution
from conin.examples.tests.expected import EXPECTED
from conin.tests.optional import needs_mip, needs_torch, torch_installed

# Check for available MIP solver
mip_solver = default_mip_solver

# Skip conditions
skipif_toulbar2_not_available = pytest.mark.skipif(
    not pytoulbar2_available, reason="pytoulbar2 not installed"
)
skipif_smoek_not_available = pytest.mark.skipif(
    not smoek_available, reason="smoek not installed"
)
skipif_gurobi_not_available = pytest.mark.skipif(
    not mip_solver or mip_solver != "gurobi", reason="Gurobi not installed"
)

# Test file paths
# The files that the tests write, relative to the working directory, which
# is a new tmp_path for each test (they used to be written next to this file,
# so tests running in parallel deleted each other's files).


@pytest.fixture(autouse=True)
def _in_tmp_path(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)


#
# DiscreteMarkovNetwork tests
#


#
# Every example in every family, solved by every method that can solve it
#

#: The methods that solve each constraint family (None: unconstrained), as
#: (method, options); the HMM examples also have HMM_METHODS.
METHODS = {
    None: [
        ("variable_elimination", {}),
        ("toulbar2", {}),
        ("integer_program", {}),
        ("integer_program", dict(use_cut_generation=True)),
        ("integer_program", dict(ip_formulation="strictly_feasible")),
    ],
    "pyomo": [
        ("integer_program", {}),
        ("integer_program", dict(use_cut_generation=True)),
        ("integer_program", dict(ip_formulation="strictly_feasible")),
    ],
    "smoek": [
        ("integer_program", {}),
        ("integer_program", dict(ip_formulation="strictly_feasible")),
        ("toulbar2", {}),
        ("variable_elimination", {}),
    ],
    "toulbar2": [("toulbar2", {})],
    "library": [
        ("integer_program", {}),
        ("integer_program", dict(ip_formulation="strictly_feasible")),
        ("toulbar2", {}),
        ("variable_elimination", {}),
    ],
}
HMM_METHODS = {
    None: [
        ("a_star", {}),
        ("viterbi", {}),
        ("integer_program", dict(ip_formulation="markov_network")),
        ("integer_program", dict(ip_formulation="network_flow")),
    ],
    "pyomo": [
        ("integer_program", dict(ip_formulation="markov_network")),
        ("integer_program", dict(ip_formulation="network_flow")),
    ],
    "library": [
        ("integer_program", dict(ip_formulation="network_flow")),
        ("a_star", {}),
        ("mvr_viterbi", {}),
    ],
}

#: The packages and solvers a method or option needs, as skip marks.
_NEEDS = {
    "toulbar2": [skipif_toulbar2_not_available],
    "integer_program": [needs_mip],
    "use_cut_generation": [skipif_gurobi_not_available],
    "mvr_viterbi": [needs_torch],
}


def _method_cases(builder, family, evidence_cases=None):
    """A pytest.param per method that can solve the example ``builder``."""
    methods = list(METHODS[family])
    if builder.__name__.endswith("_hmm"):
        methods += HMM_METHODS.get(family, [])
    cases = []
    for method, options in methods:
        marks = list(_NEEDS.get(method, []))
        if options.get("use_cut_generation"):
            marks += _NEEDS["use_cut_generation"]
        name = "-".join([method] + [f"{k}={v}" for k, v in options.items()])
        for evidence_id, evidence, expected in evidence_cases or [(None, None, None)]:
            ids = [builder.__name__ + (f"[{family}]" if family else ""), name]
            if evidence_id:
                ids.append(evidence_id)
            cases.append(
                pytest.param(
                    builder,
                    family,
                    method,
                    options,
                    evidence,
                    expected,
                    marks=marks,
                    id="-".join(ids),
                )
            )
    return cases


def _solve(builder, family, method, options, **kwargs):
    model = build(builder, family)
    if method == "integer_program":
        skip_if_too_big_for_solver(builder, mip_solver)
        kwargs["solver"] = mip_solver
    return fmap_query(model, method=method, **options, **kwargs)


def _no_evidence_cases():
    return [
        case
        for builder, family in (p.values for p in example_cases())
        if not builder.__name__.endswith("_hmm")
        for case in _method_cases(builder, family)
    ]


@pytest.mark.parametrize(
    "builder,family,method,options,evidence,expected", _no_evidence_cases()
)
def test_example_every_method(builder, family, method, options, evidence, expected):
    kwargs, solution = EXPECTED[builder.__name__]
    results = _solve(builder, family, method, options, **kwargs)
    if solution is None:
        assert results.solutions == () and has_no_solution(results)
        assert results.status == "ok" and results.termination_message
    else:
        assert results.solution.states == solution
    assert type(results.solve_time) is float


#: (id, evidence, solution) of the HMM examples.
_STICKY_EVIDENCE = [
    ("list-h0", ["o0", "o0", "o1", "o0", "o0"], ["h0"] * 5),
    ("list-h1", ["o0", "o1", "o1", "o1", "o1"], ["h1"] * 5),
    (
        "dict-h0",
        {0: "o0", 1: "o0", 2: "o1", 3: "o0", 4: "o0"},
        dict.fromkeys(range(5), "h0"),
    ),
    (
        "dict-h1",
        {0: "o0", 1: "o1", 2: "o1", 3: "o1", 4: "o1"},
        dict.fromkeys(range(5), "h1"),
    ),
]
_H0_COUNT_EVIDENCE = [
    ("list-o0", ["o0"] * 15, ["h1"] * 3 + ["h0"] * 12),
    ("list-o1", ["o0"] + ["o1"] * 14, ["h0"] * 10 + ["h1"] * 5),
    (
        "dict-o0",
        dict.fromkeys(range(15), "o0"),
        dict(enumerate(["h1"] * 3 + ["h0"] * 12)),
    ),
    (
        "dict-o1",
        {0: "o0", **dict.fromkeys(range(1, 15), "o1")},
        dict(enumerate(["h0"] * 10 + ["h1"] * 5)),
    ),
]
#: Evidence on the weather DBNs (stop=4), as (id, evidence, solution).
_WEATHER_EVIDENCE = {
    **{("O", t): o for t, o in enumerate(["Wet", "Wet", "Dry", "Dry", "Dry"])},
    **{("H", t): "Medium" for t in range(5)},
}
_WEATHER = {
    "weather_dbn": {
        **_WEATHER_EVIDENCE,
        **{("T", t): v for t, v in enumerate(["Hot", "Hot", "Mild", "Hot", "Hot"])},
        **{
            ("W", t): v
            for t, v in enumerate(["Cloudy", "Rainy", "Sunny", "Sunny", "Sunny"])
        },
    },
    "weather_two_rainy_dbn": {
        **_WEATHER_EVIDENCE,
        **{("T", t): v for t, v in enumerate(["Hot", "Mild", "Cold", "Hot", "Hot"])},
        **{
            ("W", t): v
            for t, v in enumerate(["Rainy", "Rainy", "Sunny", "Sunny", "Sunny"])
        },
    },
}


def _evidence_cases():
    cases = []
    hmm_examples = conin.examples.hidden_markov_model
    dbn_examples = conin.examples.dynamic_bayesian_network
    cases += _method_cases(hmm_examples.sticky_hmm, None, _STICKY_EVIDENCE)
    for family in families(hmm_examples.sticky_h0_count_hmm):
        cases += _method_cases(
            hmm_examples.sticky_h0_count_hmm, family, _H0_COUNT_EVIDENCE
        )
    cases += _method_cases(
        dbn_examples.weather_dbn,
        None,
        [("evidence", _WEATHER_EVIDENCE, _WEATHER["weather_dbn"])],
    )
    for family in families(dbn_examples.weather_two_rainy_dbn):
        cases += _method_cases(
            dbn_examples.weather_two_rainy_dbn,
            family,
            [("evidence", _WEATHER_EVIDENCE, _WEATHER["weather_two_rainy_dbn"])],
        )
    return cases


@pytest.mark.parametrize(
    "builder,family,method,options,evidence,expected", _evidence_cases()
)
def test_example_with_evidence(builder, family, method, options, evidence, expected):
    kwargs = {"evidence": evidence}
    if builder.__name__.endswith("_dbn"):
        kwargs.update(stop=4, solution_with_evidence=True)
    results = _solve(builder, family, method, options, **kwargs)
    assert results.solution.states == expected


def _file_cases():
    """The methods that write a model file, for one example of each type."""
    cases = []
    for builder in (
        conin.examples.markov_network.abc_all_different_mn,
        conin.examples.bayesian_network.cancer_dyspnoea_xray_differ_bn,
        conin.examples.dynamic_bayesian_network.weather_two_rainy_dbn,
        conin.examples.hidden_markov_model.sticky_h0_count_hmm,
    ):
        for family in ("pyomo", "toulbar2", "library"):
            if family in families(builder):
                cases += _method_cases(builder, family)
    return [
        c
        for c in cases
        if c.values[2] in ("integer_program", "toulbar2", "variable_elimination")
        and not c.values[3]
    ]


@pytest.mark.parametrize(
    "builder,family,method,options,evidence,expected", _file_cases()
)
def test_example_writes_its_model_file(
    builder, family, method, options, evidence, expected, tmp_path
):
    kwargs = dict(EXPECTED[builder.__name__][0])
    if method == "integer_program":
        path = tmp_path / "model.lp"
        kwargs["write_lp_file"] = str(path)
    else:
        path = tmp_path / "model.uai"
        kwargs["write_uai_file"] = str(path)
    _solve(builder, family, method, options, **kwargs)
    assert path.stat().st_size > 0


#
# Every example solves to the solution its docstring gives, in every family
#

#: The method that solves each constraint family (None: unconstrained).
METHOD = {
    None: "variable_elimination",
    "pyomo": "integer_program",
    "smoek": "integer_program",
    "toulbar2": "toulbar2",
    "library": "variable_elimination",
}


def test_every_example_has_an_expected_solution():
    names = {p.values[0].__name__ for p in example_cases()}
    assert names == set(EXPECTED)


def _solution_cases():
    # The families solved by integer_program need a MIP solver.
    return [
        pytest.param(
            *p.values,
            id=p.id,
            marks=[needs_mip] if METHOD[p.values[1]] == "integer_program" else [],
        )
        for p in example_cases()
    ]


@pytest.mark.parametrize("builder,family", _solution_cases())
def test_example_solution(builder, family):
    model = build(builder, family)
    kwargs, expected = EXPECTED[builder.__name__]
    method = METHOD[family]
    if method == "integer_program":
        skip_if_too_big_for_solver(builder, mip_solver)
        kwargs = dict(kwargs, solver=mip_solver)
    if method == "toulbar2" and not pytoulbar2_available:
        pytest.skip("pytoulbar2 not installed")
    if method == "mvr_viterbi" and not torch_installed:
        pytest.skip("torch not installed")
    results = fmap_query(model, method=method, **kwargs)
    if expected is None:
        assert results.solutions == () and has_no_solution(results)
        assert results.status == "ok"
    else:
        assert results.solution.states == expected
        assert results.termination_condition == "optimal"

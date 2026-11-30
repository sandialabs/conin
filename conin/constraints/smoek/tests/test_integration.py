"""
Integration tests for the smoek algebraic modeling extension.

These tests verify end-to-end functionality by creating constrained models,
checking the MAP solutions against brute force and comparing results with the
traditional constraint syntax.
"""

import itertools
from types import SimpleNamespace

import pytest
from conin.util import try_import

with try_import() as smoek_available:
    import smoek  # noqa: F401

if not smoek_available:
    pytestmark = pytest.mark.skip(reason="Smoek not installed")


import pyomo.environ as pyo

from conin.config import default_mip_solver
from conin.examples.bayesian_network import cancer1_BN
from conin.examples.hidden_markov_model import create_chmm1_smoek, create_hmm1
from conin.constrained_models import ConstrainedGraphicalModel
from conin.algorithms.inference import map_query
from conin.algorithms.feasibility import is_feasible
from conin.algorithms.scoring import log_potential
from conin.exceptions import InvalidInputError
from conin import pyomo_constraint_fn, smoek_constraint_fn
from conin.util import try_import

with try_import() as pytoulbar2_available:
    import pytoulbar2  # noqa: F401

skipif_toulbar2_not_available = pytest.mark.skipif(
    not pytoulbar2_available, reason="pytoulbar2 not installed"
)
needs_mip = pytest.mark.skipif(default_mip_solver is None, reason="no MIP solver")


EVIDENCE = {"Pollution": 0, "Smoker": 1}


def V(states, node, value):
    """The value of the indicator variable V(node, value) in an assignment."""
    return int(states[node] == value)


# (smoek constraint expressions, the same constraints on an assignment, data).
# Without constraints the MAP solution is Cancer=1, Dyspnoea=1, Xray=1, so
# every case but the last excludes it.
CASES = {
    "addition": (
        lambda m, d: m.V("Dyspnoea", 1) + m.V("Xray", 1) <= 1,
        lambda s, d: V(s, "Dyspnoea", 1) + V(s, "Xray", 1) <= 1,
        None,
    ),
    "subtraction": (
        lambda m, d: m.V("Xray", 1) - m.V("Dyspnoea", 1) >= 1,
        lambda s, d: V(s, "Xray", 1) - V(s, "Dyspnoea", 1) >= 1,
        None,
    ),
    "multiplication_by_constant": (
        lambda m, d: 2 * m.V("Dyspnoea", 1) + m.V("Xray", 1) <= 2,
        lambda s, d: 2 * V(s, "Dyspnoea", 1) + V(s, "Xray", 1) <= 2,
        None,
    ),
    "complex_expression": (
        lambda m, d: 2 * m.V("Dyspnoea", 1) + 3 * m.V("Xray", 1) - m.V("Cancer", 0)
        <= 3,
        lambda s, d: 2 * V(s, "Dyspnoea", 1) + 3 * V(s, "Xray", 1) - V(s, "Cancer", 0)
        <= 3,
        None,
    ),
    "greater_than_or_equal": (
        lambda m, d: m.V("Dyspnoea", 0) + m.V("Xray", 0) >= 1,
        lambda s, d: V(s, "Dyspnoea", 0) + V(s, "Xray", 0) >= 1,
        None,
    ),
    "equality": (
        lambda m, d: m.V("Dyspnoea", 1) == 0,
        lambda s, d: V(s, "Dyspnoea", 1) == 0,
        None,
    ),
    "data": (
        lambda m, d: m.V("Dyspnoea", 1) + m.V("Xray", 1) <= d.limit,
        lambda s, d: V(s, "Dyspnoea", 1) + V(s, "Xray", 1) <= d.limit,
        SimpleNamespace(limit=0),
    ),
    "multiple_constraints": (
        lambda m, d: [
            m.V("Dyspnoea", 1) + m.V("Xray", 1) <= 1,
            m.V("Dyspnoea", 0) + m.V("Xray", 0) <= 1,
        ],
        lambda s, d: V(s, "Dyspnoea", 1) + V(s, "Xray", 1) <= 1
        and V(s, "Dyspnoea", 0) + V(s, "Xray", 0) <= 1,
        None,
    ),
    "non_binding": (
        lambda m, d: [
            m.V("Dyspnoea", 1) - m.V("Xray", 1) >= -1,
            m.V("Dyspnoea", 0) + m.V("Xray", 0) >= 0,
        ],
        lambda s, d: True,
        None,
    ),
}

METHODS = [
    pytest.param("integer_program", marks=needs_mip),
    pytest.param("toulbar2", marks=skipif_toulbar2_not_available),
    "variable_elimination",
]


def brute_force_map(pgm, accepts, data):
    free = [node for node in pgm.nodes if node not in EVIDENCE]
    best = None
    for values in itertools.product(*(pgm.states_of(node) for node in free)):
        states = dict(zip(free, values), **EVIDENCE)
        if accepts(states, data):
            score = log_potential(pgm, states)
            if best is None or score > best[0]:
                best = (score, states)
    return best


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("case", list(CASES))
def test_smoek_constraints_match_brute_force(case, method):
    expression, accepts, data = CASES[case]
    pgm = cancer1_BN().pgm

    @smoek_constraint_fn()
    def constraint(model, data):
        return expression(model, data)

    cpgm = ConstrainedGraphicalModel(pgm, constraints=constraint, data=data)
    result = map_query(cpgm, method=method, evidence=EVIDENCE)

    states = dict(result.solution.states, **EVIDENCE)
    assert accepts(states, data)
    score, expected = brute_force_map(pgm, accepts, data)
    assert states == expected
    assert result.solution.log_potential == pytest.approx(score)
    if case != "non_binding":
        unconstrained = map_query(pgm, method="variable_elimination", evidence=EVIDENCE)
        assert result.solution.states != unconstrained.solution.states


class TestBasicSmoekConstraints:
    """Test basic smoek constraint functionality."""

    @needs_mip
    def test_comparison_with_traditional_syntax(self):
        """Test that algebraic and traditional syntax produce same results."""
        pgm = cancer1_BN().pgm

        # Traditional syntax
        @pyomo_constraint_fn()
        def traditional_constraint(model):
            model.c = pyo.ConstraintList()
            model.c.add(model.V("Dyspnoea", 1) + model.V("Xray", 1) <= 1)
            model.c.add(model.V("Dyspnoea", 0) + model.V("Xray", 0) <= 1)

        # Algebraic syntax
        @smoek_constraint_fn()
        def smoek_constraint(model, data):
            return [
                model.V("Dyspnoea", 1) + model.V("Xray", 1) <= 1,
                model.V("Dyspnoea", 0) + model.V("Xray", 0) <= 1,
            ]

        # Test both
        evidence = {"Pollution": 0, "Smoker": 1}

        cpgm_traditional = ConstrainedGraphicalModel(
            pgm, constraints=traditional_constraint
        )
        result_traditional = map_query(
            cpgm_traditional, method="integer_program", evidence=evidence
        )

        cpgm_smoek = ConstrainedGraphicalModel(pgm, constraints=smoek_constraint)
        result_smoek = map_query(
            cpgm_smoek, method="integer_program", evidence=evidence
        )

        # Results should be identical
        assert result_traditional.solution.states == result_smoek.solution.states

    @needs_mip
    def test_mixing_constraint_styles(self):
        """Smoek constraints can be combined with Pyomo constraints.

        The integer program accepts both families; toulbar2 accepts neither
        Pyomo constraints nor the mix.
        """
        pgm = cancer1_BN().pgm

        @pyomo_constraint_fn()
        def traditional_constraint(model):
            model.no_both = pyo.ConstraintList()
            model.no_both.add(model.V("Dyspnoea", 1) + model.V("Xray", 1) <= 1)

        @smoek_constraint_fn()
        def smoek_constraint(model, data):
            return model.V("Dyspnoea", 0) + model.V("Xray", 0) <= 1

        evidence = {"Pollution": 0, "Smoker": 1}
        both = ConstrainedGraphicalModel(
            pgm, constraints=[traditional_constraint, smoek_constraint]
        )
        results = map_query(both, method="integer_program", evidence=evidence)
        states = results.solution.states
        assert states["Dyspnoea"] + states["Xray"] <= 1
        assert (1 - states["Dyspnoea"]) + (1 - states["Xray"]) <= 1
        with pytest.raises(InvalidInputError, match="constraint families"):
            map_query(both, method="toulbar2", evidence=evidence)


def _aux_attached(m):
    m.both = smoek.binary_variable()
    return [m.both >= m.V("Dyspnoea", 1) + m.V("Xray", 1) - 1, m.both == 0]


def _aux_detached(m):
    both = smoek.binary_variable(name="both")
    return [both >= m.V("Dyspnoea", 1) + m.V("Xray", 1) - 1, both == 0]


def _aux_indexed(m):
    m.slots = smoek.range(stop=2)
    i = smoek.index()
    m.both = smoek.variable(domain=smoek.Binary, forall=smoek.forall(i in m.slots))
    return [m.both[0] >= m.V("Dyspnoea", 1) + m.V("Xray", 1) - 1, m.both[0] == 0]


def _aux_count(m):
    m.both = smoek.variable(domain=smoek.Integers).bounds(0, 3)
    return [
        m.both == m.V("Cancer", 1) + m.V("Dyspnoea", 1) + m.V("Xray", 1),
        m.both <= 1,
    ]


def _aux_shifted_count(m):
    m.both = smoek.variable(domain=smoek.Integers).bounds(2, 5)
    return [m.both - 2 == m.V("Dyspnoea", 1) + m.V("Xray", 1), m.both <= 2]


def _aux_single_value(m):
    m.both = smoek.variable(domain=smoek.Integers).bounds(0, 0)
    return [m.both + m.V("Dyspnoea", 1) + m.V("Xray", 1) <= 1]


def _aux_continuous(m):
    m.both = smoek.variable().bounds(0, 1)
    return [m.both >= m.V("Dyspnoea", 1) + m.V("Xray", 1) - 1, m.both <= 0]


def _aux_unbounded(m):
    m.both = smoek.variable(domain=smoek.Integers)
    return [m.both >= m.V("Dyspnoea", 1) + m.V("Xray", 1) - 1, m.both <= 0]


def _not_both(s, d):
    return V(s, "Dyspnoea", 1) + V(s, "Xray", 1) <= 1


# Smoek constraints that declare their own variable, named "both":
# (constraint expressions, the same constraints on an assignment).  toulbar2
# supports the binary and bounded integer ones.
AUX_VARIABLE_CASES = {
    "attached": (_aux_attached, _not_both),
    "detached": (_aux_detached, _not_both),
    "indexed": (_aux_indexed, _not_both),
    "count": (
        _aux_count,
        lambda s, d: V(s, "Cancer", 1) + V(s, "Dyspnoea", 1) + V(s, "Xray", 1) <= 1,
    ),
    "shifted_count": (
        _aux_shifted_count,
        lambda s, d: V(s, "Dyspnoea", 1) + V(s, "Xray", 1) == 0,
    ),
    "single_value": (_aux_single_value, _not_both),
}
NOT_TOULBAR2_CASES = {
    "continuous": (_aux_continuous, _not_both, "is continuous"),
    "unbounded": (_aux_unbounded, _not_both, "has no finite bounds"),
}


def _aux_variable_model(expression):
    constraint = smoek_constraint_fn(name="no_both")(expression)
    return ConstrainedGraphicalModel(cancer1_BN().pgm, constraints=constraint)


@pytest.mark.parametrize(
    "method",
    [
        pytest.param("integer_program", marks=needs_mip),
        pytest.param("toulbar2", marks=skipif_toulbar2_not_available),
    ],
)
@pytest.mark.parametrize("case", list(AUX_VARIABLE_CASES))
def test_smoek_variables_match_brute_force(case, method):
    expression, accepts = AUX_VARIABLE_CASES[case]
    result = map_query(
        _aux_variable_model(expression), method=method, evidence=EVIDENCE
    )
    score, expected = brute_force_map(cancer1_BN().pgm, accepts, None)
    assert dict(result.solution.states, **EVIDENCE) == expected
    assert result.solution.log_potential == pytest.approx(score)


@needs_mip
@pytest.mark.parametrize("case", list(NOT_TOULBAR2_CASES))
def test_integer_program_supports_other_smoek_variables(case):
    expression, accepts, _ = NOT_TOULBAR2_CASES[case]
    result = map_query(
        _aux_variable_model(expression), method="integer_program", evidence=EVIDENCE
    )
    _, expected = brute_force_map(cancer1_BN().pgm, accepts, None)
    assert dict(result.solution.states, **EVIDENCE) == expected


@skipif_toulbar2_not_available
@pytest.mark.parametrize("case", list(NOT_TOULBAR2_CASES))
def test_toulbar2_rejects_continuous_and_unbounded_smoek_variables(case):
    expression, _, problem = NOT_TOULBAR2_CASES[case]
    with pytest.raises(NotImplementedError, match=f"variable both, which {problem}"):
        map_query(_aux_variable_model(expression), method="toulbar2", evidence=EVIDENCE)


@skipif_toulbar2_not_available
def test_toulbar2_smoek_variables_on_an_hmm():
    """An integer counter of the time steps in h0, as create_chmm1_smoek."""

    @smoek_constraint_fn
    def ten_to_twelve_zeros(M, D):
        M.zeros = smoek.variable(domain=smoek.Integers).bounds(10, 12)
        return M.zeros == sum(M.V("H", t, "h0") for t in D.T)

    observed = ["o0"] * 15
    cmodel = ConstrainedGraphicalModel(create_hmm1(), constraints=ten_to_twelve_zeros)
    result = map_query(cmodel, method="toulbar2", evidence=observed)
    expected = map_query(create_chmm1_smoek(), method="toulbar2", evidence=observed)
    assert result.solutions == expected.solutions
    assert 10 <= result.solution.states.count("h0") <= 12


# The components of CONIN's integer program (x, y, c1, c2 and the objective o).
@needs_mip
@pytest.mark.parametrize("name", ["x", "y", "c1", "c2", "o"])
def test_smoek_names_do_not_replace_integer_program_components(name, caplog):
    def no_both(m):
        both = smoek.binary_variable()
        con = smoek.constraint().expr(m.V("Dyspnoea", 1) + m.V("Xray", 1) <= 1)
        aux = smoek.constraint().expr(both >= m.V("Dyspnoea", 1) + m.V("Xray", 1) - 1)
        if name in ("x", "y"):
            m.add_components(**{name: both, "c": con, "aux": aux})
        else:
            m.add_components(**{"both": both, name: con, "aux": aux})

    cpgm = ConstrainedGraphicalModel(
        cancer1_BN().pgm, constraints=smoek_constraint_fn(name="no_both")(no_both)
    )
    result = map_query(cpgm, method="integer_program", evidence=EVIDENCE)
    score, expected = brute_force_map(
        cancer1_BN().pgm,
        lambda s, d: V(s, "Dyspnoea", 1) + V(s, "Xray", 1) <= 1,
        None,
    )
    assert dict(result.solution.states, **EVIDENCE) == expected
    assert result.solution.log_potential == pytest.approx(score)
    assert "Implicitly replacing" not in caplog.text


# The attributes of the temporary Pyomo model of the toulbar2 translation.
@skipif_toulbar2_not_available
@pytest.mark.parametrize("name", ["V_to_tb2", "V_conin_temp"])
def test_smoek_names_do_not_replace_toulbar2_translation_attributes(name, caplog):
    def no_both(m):
        con = smoek.constraint().expr(m.V("Dyspnoea", 1) + m.V("Xray", 1) <= 1)
        m.add_components(**{name: con})

    cpgm = ConstrainedGraphicalModel(
        cancer1_BN().pgm, constraints=smoek_constraint_fn(name="no_both")(no_both)
    )
    result = map_query(cpgm, method="toulbar2", evidence=EVIDENCE)
    _, expected = brute_force_map(
        cancer1_BN().pgm,
        lambda s, d: V(s, "Dyspnoea", 1) + V(s, "Xray", 1) <= 1,
        None,
    )
    assert dict(result.solution.states, **EVIDENCE) == expected
    assert "replacing" not in caplog.text.lower()
    assert "Reassigning" not in caplog.text


ALL_AUX_VARIABLE_CASES = {
    case: expression_and_accepts[0]
    for cases in (AUX_VARIABLE_CASES, NOT_TOULBAR2_CASES)
    for case, expression_and_accepts in cases.items()
}


@pytest.mark.parametrize("case", list(ALL_AUX_VARIABLE_CASES))
def test_variable_elimination_rejects_smoek_variables(case):
    model = _aux_variable_model(ALL_AUX_VARIABLE_CASES[case])
    with pytest.raises(NotImplementedError, match=r"variable both(\[0\])?, which"):
        map_query(model, method="variable_elimination", evidence=EVIDENCE)


def test_a_star_rejects_smoek_variables():
    @smoek_constraint_fn
    def some_h0(M, D):
        M.any_h0 = smoek.binary_variable()
        return M.any_h0 <= sum(M.V("H", t, "h0") for t in D.T)

    cmodel = ConstrainedGraphicalModel(create_hmm1(), constraints=some_h0)
    with pytest.raises(NotImplementedError, match="variable any_h0, which.*A\\*"):
        map_query(cmodel, method="a_star", evidence=["o0"] * 3)


@pytest.mark.parametrize("case", list(ALL_AUX_VARIABLE_CASES))
def test_is_feasible_rejects_smoek_variables(case):
    states = dict(EVIDENCE, Cancer=1, Dyspnoea=1, Xray=0)
    model = _aux_variable_model(ALL_AUX_VARIABLE_CASES[case])
    with pytest.raises(NotImplementedError, match="factor-oracle translation"):
        is_feasible(model, states)

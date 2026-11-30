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
            model.c1 = pyo.ConstraintList()
            model.c1.add(model.V("Dyspnoea", 1) + model.V("Xray", 1) <= 1)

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


# Smoek constraints that declare their own variable: "not both Dyspnoea=1 and
# Xray=1" through an auxiliary binary.
AUX_VARIABLE_CASES = {
    "attached": _aux_attached,
    "detached": _aux_detached,
    "indexed": _aux_indexed,
}


def _aux_variable_model(case):
    constraint = smoek_constraint_fn(name="no_both")(AUX_VARIABLE_CASES[case])
    return ConstrainedGraphicalModel(cancer1_BN().pgm, constraints=constraint)


@needs_mip
@pytest.mark.parametrize("case", list(AUX_VARIABLE_CASES))
def test_integer_program_supports_smoek_variables(case):
    result = map_query(
        _aux_variable_model(case), method="integer_program", evidence=EVIDENCE
    )
    _, expected = brute_force_map(
        cancer1_BN().pgm,
        lambda s, d: V(s, "Dyspnoea", 1) + V(s, "Xray", 1) <= 1,
        None,
    )
    assert dict(result.solution.states, **EVIDENCE) == expected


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


@pytest.mark.parametrize(
    "method",
    [
        pytest.param("toulbar2", marks=skipif_toulbar2_not_available),
        "variable_elimination",
    ],
)
@pytest.mark.parametrize("case", list(AUX_VARIABLE_CASES))
def test_other_methods_reject_smoek_variables(case, method):
    with pytest.raises(NotImplementedError, match=r"variable both(\[0\])?, which"):
        map_query(_aux_variable_model(case), method=method, evidence=EVIDENCE)


@pytest.mark.parametrize("case", list(AUX_VARIABLE_CASES))
def test_is_feasible_rejects_smoek_variables(case):
    states = dict(EVIDENCE, Cancer=1, Dyspnoea=1, Xray=0)
    with pytest.raises(NotImplementedError, match="factor-oracle translation"):
        is_feasible(_aux_variable_model(case), states)

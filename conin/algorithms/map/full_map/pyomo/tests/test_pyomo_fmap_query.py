"""MAP queries with the integer program on the pyomo representations (moved from the representation tests)."""

import munch
import pyomo.environ as pyo
import pytest

import conin.examples.hidden_markov_model as hex_
import conin.examples.markov_network as mex
from conin.config import default_mip_solver
from conin.constrained_models import ConstrainedGraphicalModel
from conin.constraints import pyomo_constraint_fn
from conin.exceptions import InvalidInputError
from conin.graphical_models import (
    DiscreteFactor,
    DiscreteMarkovNetwork,
    HiddenMarkovModel,
)
from conin.algorithms.map.full_map import fmap_query
import conin.examples.hidden_markov_model as tc
from conin.tests.optional import needs_mip
from conin.examples.tests.builders import in_family


@pytest.mark.parametrize("evidence", [None, "o0o1", {0: "o0", 2: "o1"}])
def test_network_flow_rejects_unsupported_evidence(evidence):
    with pytest.raises(InvalidInputError, match="evidence .* on an HMM"):
        fmap_query(
            hex_.sticky_hmm(),
            method="integer_program",
            evidence=evidence,
            ip_formulation="network_flow",
        )


def test_network_flow_rejects_unsupported_model():
    with pytest.raises(InvalidInputError, match="network_flow"):
        fmap_query(
            mex.abc_mn(),
            method="integer_program",
            evidence=["o0", "o1"],
            ip_formulation="network_flow",
        )


@needs_mip
def test_network_flow_smoek_constraints():
    pytest.importorskip("smoek")
    results = fmap_query(
        in_family(hex_.sticky_h0_count_hmm(), "smoek"),
        method="integer_program",
        evidence=["o0"] * 15,
        ip_formulation="network_flow",
        solver=default_mip_solver,
    )
    assert results.solution.states == ["h1"] * 3 + ["h0"] * 12


def test_hmm_unknown_ip_formulation_raises():
    with pytest.raises(
        InvalidInputError,
        match="ip_formulation.*'markov_network', 'strictly_feasible' or 'network_flow'",
    ):
        fmap_query(
            hex_.sticky_hmm(),
            method="integer_program",
            evidence=["o0", "o1"],
            ip_formulation="bogus",
        )


@needs_mip
@pytest.mark.parametrize(
    "ip_formulation", [None, "markov_network", "strictly_feasible", "network_flow"]
)
@pytest.mark.parametrize("evidence", [["o0", "o1", "o1"], {0: "o0", 1: "o1", 2: "o1"}])
def test_hmm_ip_formulations_agree(ip_formulation, evidence):
    results = fmap_query(
        hex_.sticky_hmm(),
        method="integer_program",
        evidence=evidence,
        ip_formulation=ip_formulation,
        solver=default_mip_solver,
    )
    expected = ["h1", "h1", "h1"]
    if isinstance(evidence, dict):
        expected = dict(enumerate(expected))
    assert results.solution.states == expected


def _deterministic_emission_hmm():
    # "x" only emits "a" and "y" only "b"; the chain never leaves its start.
    return HiddenMarkovModel(
        start_probs={"x": 0.6, "y": 0.4},
        transition_probs={("x", "x"): 1.0, ("y", "y"): 1.0},
        emission_probs={("x", "a"): 1.0, ("y", "b"): 1.0},
    )


@needs_mip
@pytest.mark.parametrize(
    "ip_formulation,condition",
    [
        # "pyomo" leaves out the rows of probability 0, so its IP is
        # infeasible and cannot tell why.
        ("markov_network", "infeasible_or_zero_probability"),
        # "pyomo_strictly_feasible" keeps them, so its IP is feasible.
        ("strictly_feasible", "zero_probability"),
    ],
)
def test_strictly_feasible_tells_zero_probability_from_infeasible(
    ip_formulation, condition
):
    results = fmap_query(
        _deterministic_emission_hmm(),
        method="integer_program",
        evidence=["a", "b"],
        ip_formulation=ip_formulation,
        solver=default_mip_solver,
    )
    assert results.solutions == ()
    assert results.status == "ok"
    assert results.termination_condition == condition


@needs_mip
@pytest.mark.parametrize(
    "ip_formulation,condition",
    [
        ("markov_network", "infeasible_or_zero_probability"),
        # Its IP is feasible without the constraints, so they are to blame.
        ("strictly_feasible", "infeasible"),
    ],
)
def test_strictly_feasible_reports_infeasible_constraints(ip_formulation, condition):
    # At least 10 "h0" in 5 time steps: no assignment satisfies the constraint.
    results = fmap_query(
        hex_.sticky_h0_count_hmm(family="pyomo"),
        method="integer_program",
        evidence=["o0"] * 5,
        ip_formulation=ip_formulation,
        solver=default_mip_solver,
    )
    assert results.solutions == ()
    assert results.status == "ok"
    assert results.termination_condition == condition
    assert results.termination_message


IP_FORMULATIONS = ["markov_network", "strictly_feasible"]


@needs_mip
@pytest.mark.parametrize("ip_formulation", IP_FORMULATIONS)
@pytest.mark.parametrize(
    "factors",
    [
        # Its only weight is log(1) = 0, the largest a weight can be.
        [[1.0, 0.0, 0.0]],
        # A=1 and A=2 each pick one row of probability 0, and the row of
        # probability 1/2 in the other factor.
        [[0.5, 0.5, 0.0], [0.5, 0.0, 0.5]],
    ],
    ids=["weight-0", "two-factors"],
)
def test_rows_of_probability_zero_are_never_the_map(ip_formulation, factors):
    # The strictly feasible IP rewarded a row of probability 0, so it found
    # only assignments of probability 0 (no solution, "zero_probability").
    mn = DiscreteMarkovNetwork(
        states={"A": [0, 1, 2]},
        factors=[DiscreteFactor(nodes=["A"], values=values) for values in factors],
    )
    results = fmap_query(
        mn,
        method="integer_program",
        ip_formulation=ip_formulation,
        solver=default_mip_solver,
    )
    assert results.termination_condition == "optimal"
    assert results.solution.states == {"A": 0}


@needs_mip
@pytest.mark.parametrize(
    "ip_formulation,condition",
    [
        ("markov_network", "infeasible_or_zero_probability"),
        ("strictly_feasible", "zero_probability"),
    ],
)
def test_factor_of_probability_zero_has_no_solution(ip_formulation, condition):
    # Every value of the factor over A is 0, so every assignment has
    # probability 0.  It raised RuntimeError("Zero-valued factor").
    mn = DiscreteMarkovNetwork(
        states={"A": [0, 1], "B": [0, 1]},
        factors=[
            DiscreteFactor(nodes=["A"], values=[0.0, 0.0]),
            DiscreteFactor(nodes=["B"], values=[0.3, 0.7]),
        ],
    )
    results = fmap_query(
        mn,
        method="integer_program",
        ip_formulation=ip_formulation,
        solver=default_mip_solver,
    )
    assert results.solutions == ()
    assert results.status == "ok"
    assert results.termination_condition == condition


@needs_mip
def test_network_flow_rejects_cut_generation():
    # Cut generation applies only to the factor formulations (it used to be
    # ignored with a warning).
    with pytest.raises(
        InvalidInputError,
        match="'use_cut_generation' .* applies only when ip_formulation",
    ):
        fmap_query(
            hex_.sticky_hmm(),
            method="integer_program",
            evidence=["o0", "o1"],
            ip_formulation="network_flow",
            use_cut_generation=True,
            solver=default_mip_solver,
        )


def _count_constraint(name, state):
    def count(model, data):
        expr = sum(model.V("H", t, state) for t in data.T) >= 1
        setattr(model, name, pyo.Constraint(expr=expr))

    return pyomo_constraint_fn(name=f"at_least_one_{state}")(count)


@needs_mip
def test_pyomo_constraints_with_distinct_names_all_apply():
    cmodel = ConstrainedGraphicalModel(
        hex_.sticky_hmm(),
        constraints=[_count_constraint("cnt0", "h0"), _count_constraint("cnt1", "h1")],
    )
    results = fmap_query(
        cmodel, method="integer_program", evidence=["o0"] * 3, solver=default_mip_solver
    )
    assert {"h0", "h1"} <= set(results.solution.states)


@needs_mip
def test_ip_inference_uses_the_pyomo_network_flow_representation():
    results = fmap_query(
        tc.sticky_h0_count_hmm(family="pyomo"),
        method="integer_program",
        ip_formulation="network_flow",
        evidence=["o0"] * 15,
        solver=default_mip_solver,
    )
    assert results.solution.states == ["h1"] * 3 + ["h0"] * 12


def _num_zeros_hmm():
    p_stay, p_err = 0.6, 0.3
    return HiddenMarkovModel(
        start_probs={0: 0.5, 1: 0.5},
        transition_probs={
            (0, 0): p_stay,
            (0, 1): 1 - p_stay,
            (1, 0): 1 - p_stay,
            (1, 1): p_stay,
        },
        emission_probs={
            (0, 0): 1 - p_err,
            (0, 1): p_err,
            (1, 0): p_err,
            (1, 1): 1 - p_err,
        },
    )


@needs_mip
def test_network_flow_constraint_reads_the_application_data():
    # A Pyomo constraint that reads data.num_zeros gets the data passed to
    # ConstrainedGraphicalModel(..., data=...).
    import pyomo.environ as pyo

    @pyomo_constraint_fn()
    def num_zeros(M, data):
        T = list(list(M.hmm.x.index_set().subsets())[0])
        M.num_zeros = pyo.Constraint(
            expr=sum(M.hmm.x[t, 0] for t in T) == data.num_zeros
        )

    chmm = ConstrainedGraphicalModel(
        _num_zeros_hmm(), num_zeros, data=munch.Munch(num_zeros=3)
    )
    results = fmap_query(
        chmm,
        method="integer_program",
        ip_formulation="network_flow",
        evidence=[0] * 8,
        solver=default_mip_solver,
    )
    assert results.solution.states.count(0) == 3


def _two_factors_over_a():
    from conin.graphical_models import DiscreteFactor, DiscreteMarkovNetwork

    return DiscreteMarkovNetwork(
        states={"A": [0, 1], "B": [0, 1]},
        factors=[
            DiscreteFactor(nodes=["A"], values=[0.9, 0.1]),
            DiscreteFactor(nodes=["A"], values=[0.4, 0.6]),
            DiscreteFactor(nodes=["A", "B"], values=[1, 2, 2, 1]),
        ],
    )


@needs_mip
def test_factors_over_the_same_nodes_fmap_query():
    # The integer program returned {"A": 1, "B": 0} (log-potential -2.12).
    results = fmap_query(_two_factors_over_a(), method="integer_program")
    assert results.solution.states == {"A": 0, "B": 1}


@needs_mip
def test_two_nodes_mn():
    # Obbens, p.18: two_nodes_mn documents no solution states
    results = fmap_query(
        mex.two_nodes_mn(), method="integer_program", solver=default_mip_solver
    )
    assert results.solution.states == {"A": 0, "B": 1}

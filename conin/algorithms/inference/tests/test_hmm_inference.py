import pytest
import pyomo.opt

from conin.util import try_import

with try_import() as or_topas_available:
    import or_topas.aos as aos  # noqa: F401

from conin import HiddenMarkovModel, map_query
from conin.algorithms.inference.oracle import a_star
from conin.constrained_models import ConstrainedGraphicalModel
from conin.exceptions import InsufficientSolutionsError
from conin.constraints.oracle.library import (
    has_maximum_number_of_occurrences_constraint,
    has_minimum_number_of_occurrences_constraint,
)

from conin.algorithms.inference.pyomo import ip_inference

import conin.examples.hidden_markov_model as tc

mip_solver = pyomo.opt.check_available_solvers("gurobi", "highs", "glpk")
mip_solver = mip_solver[0] if mip_solver else None

# TODO IP Testing
# TODO Viterbi/LP Testing


@pytest.fixture
def hmm():
    return tc.sticky_hmm()


@pytest.fixture
def chmm1_pyomo():
    return tc.sticky_h0_count_hmm(family="pyomo")


@pytest.fixture
def chmm1_pyomo_aos():
    return tc.ranked_h0_cap_hmm(family="pyomo")


@pytest.fixture
def chmm2_pyomo_aos():
    return tc.ranked_three_state_h1_cap_hmm(family="pyomo")


@pytest.fixture
def lb():
    return 10


@pytest.fixture
def ub():
    return 12


@pytest.fixture
def constraints(lb, ub):
    num_zeros_lb = has_minimum_number_of_occurrences_constraint(val="h0", count=lb)
    num_zeros_ub = has_maximum_number_of_occurrences_constraint(val="h0", count=ub)
    return [num_zeros_lb, num_zeros_ub]


@pytest.fixture
def chmm(hmm, constraints):

    return ConstrainedGraphicalModel(hmm, constraints)


class Test_Inference_ip:

    @pytest.mark.skipif(not mip_solver, reason="No mip solver installed")
    def test_ip(self, chmm, chmm1_pyomo):
        observed = ["o1", "o0", "o0", "o0", "o0", "o0", "o0", "o0", "o0", "o0"]

        inferred1 = a_star(hmm=chmm, observed=observed).solutions[0].states

        inferred2 = (
            ip_inference(
                hmm=chmm1_pyomo,
                observed=observed,
                solver=mip_solver,
            )
            .solutions[0]
            .states
        )

        assert inferred1 == inferred2
        assert inferred2 == [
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

    @pytest.mark.skipif(not or_topas_available, reason="or_topas is not installed")
    @pytest.mark.skipif(not mip_solver, reason="No mip solver installed")
    def test_ip_aos_trivial(self, chmm1_pyomo):
        observed = ["o1", "o0", "o0", "o0", "o0", "o0", "o0", "o0", "o0", "o0"]
        solver_options = dict(
            num_solutions=1,
            rel_opt_gap=None,
            abs_opt_gap=None,
            solver_options={},
            pool_manager=None,
            solver=mip_solver,
            topas_method="balas",
        )
        solver = "or_topas"

        inferred2 = (
            ip_inference(
                hmm=chmm1_pyomo,
                observed=observed,
                solver=solver,
                solver_options=solver_options,
            )
            .solutions[0]
            .states
        )

        assert inferred2 == [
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

    @pytest.mark.skipif(not or_topas_available, reason="or_topas is not installed")
    @pytest.mark.skipif(not mip_solver, reason="No mip solver installed")
    def test_ip_aos_1(self, chmm1_pyomo_aos):
        # this test does not run into the constraints that limit inference
        observed = ["o1", "o0", "o0", "o0", "o0", "o0", "o0", "o0", "o0", "o0"]
        solver_options = dict(
            num_solutions=2,
            rel_opt_gap=None,
            abs_opt_gap=None,
            solver_options={},
            pool_manager=None,
            solver=mip_solver,
            topas_method="balas",
        )
        solver = "or_topas"
        ip_results = ip_inference(
            hmm=chmm1_pyomo_aos,
            observed=observed,
            solver=solver,
            solver_options=solver_options,
        )
        inferred2 = ip_results.solutions[0].states
        inferred_second_best = ip_results.solutions[1].states

        assert inferred2 == [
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

        assert inferred_second_best == [
            "h1",
            "h1",
            "h1",
            "h1",
            "h1",
            "h1",
            "h1",
            "h1",
            "h1",
            "h1",
        ]

    @pytest.mark.skipif(not or_topas_available, reason="or_topas is not installed")
    @pytest.mark.skipif(not mip_solver, reason="No mip solver installed")
    def test_ip_aos_2(self, chmm1_pyomo_aos):
        # this test does run into the constraints that limit inference
        observed = [
            "o1",
            "o0",
            "o0",
            "o0",
            "o0",
            "o0",
            "o0",
            "o0",
            "o0",
            "o0",
            "o0",
            "o0",
            "o0",
            "o0",
        ]
        solver_options = dict(
            num_solutions=1,
            rel_opt_gap=None,
            abs_opt_gap=None,
            solver_options={},
            pool_manager=None,
            solver=mip_solver,
            topas_method="balas",
        )
        solver = "or_topas"
        ip_results = ip_inference(
            hmm=chmm1_pyomo_aos,
            observed=observed,
            solver=solver,
            solver_options=solver_options,
        )
        inferred2 = ip_results.solutions[0].states

        assert inferred2 == [
            "h1",
            "h1",
            "h1",
            "h1",
            "h1",
            "h1",
            "h1",
            "h1",
            "h1",
            "h1",
            "h1",
            "h1",
            "h1",
            "h1",
        ]

    @pytest.mark.skipif(not or_topas_available, reason="or_topas is not installed")
    @pytest.mark.skipif(not mip_solver, reason="No mip solver installed")
    def test_ip_aos_3(self, chmm2_pyomo_aos):
        # this test does not run into the constraints that limit inference

        # best sol is h0*length
        # second best is h1*length
        # third best is h2, h0*(length-1)
        # fourth best is h1,h2, h0*(length-2)
        # if length > 12, second best can't happen, move sols up one
        observed = ["o1", "o0", "o0", "o0", "o0", "o0", "o0", "o0", "o0", "o0"]
        solver_options = dict(
            num_solutions=4,
            rel_opt_gap=None,
            abs_opt_gap=None,
            solver_options={},
            pool_manager=None,
            solver=mip_solver,
            topas_method="balas",
        )
        solver = "or_topas"
        ip_results = ip_inference(
            hmm=chmm2_pyomo_aos,
            observed=observed,
            solver=solver,
            solver_options=solver_options,
        )
        inferred2 = ip_results.solutions[0].states
        inferred_second_best = ip_results.solutions[1].states
        inferred_third_best = ip_results.solutions[2].states
        inferred_fourth_best = ip_results.solutions[3].states

        assert inferred2 == [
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

        assert inferred_second_best == [
            "h1",
            "h1",
            "h1",
            "h1",
            "h1",
            "h1",
            "h1",
            "h1",
            "h1",
            "h1",
        ]

        assert inferred_third_best == [
            "h2",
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
        assert inferred_fourth_best == [
            "h1",
            "h2",
            "h0",
            "h0",
            "h0",
            "h0",
            "h0",
            "h0",
            "h0",
            "h0",
        ]

    @pytest.mark.skipif(not or_topas_available, reason="or_topas is not installed")
    @pytest.mark.skipif(not mip_solver, reason="No mip solver installed")
    def test_ip_aos_4(self, chmm2_pyomo_aos):
        # this test does run into the constraints that limit inference
        # length = 14

        # best sol is h0*length
        # second best is h1*length
        # third best is h2, h0*(length-1)
        # fourth best is h1,h2, h0*(length-2)
        # if length > 12, second best can't happen, move sols up one
        observed = [
            "o1",
            "o0",
            "o0",
            "o0",
            "o0",
            "o0",
            "o0",
            "o0",
            "o0",
            "o0",
            "o0",
            "o0",
            "o0",
            "o0",
        ]
        solver_options = dict(
            num_solutions=4,
            rel_opt_gap=None,
            abs_opt_gap=None,
            solver_options={},
            pool_manager=None,
            solver=mip_solver,
            topas_method="balas",
        )
        solver = "or_topas"
        ip_results = ip_inference(
            hmm=chmm2_pyomo_aos,
            observed=observed,
            solver=solver,
            solver_options=solver_options,
        )
        inferred2 = ip_results.solutions[0].states
        inferred_second_best = ip_results.solutions[1].states
        inferred_third_best = ip_results.solutions[2].states

        assert inferred2 == [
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
            "h0",
            "h0",
        ]

        assert inferred_second_best == [
            "h2",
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
            "h0",
        ]

        assert inferred_third_best == [
            "h1",
            "h2",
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

    @pytest.mark.skipif(not mip_solver, reason="No mip solver installed")
    def test_ip2(self, chmm, chmm1_pyomo):
        observed = ["o1", "o1", "o1", "o1", "o1", "o1", "o1", "o1", "o1", "o1"]

        inferred1 = a_star(hmm=chmm, observed=observed).solutions[0].states

        inferred2 = (
            ip_inference(
                hmm=chmm1_pyomo,
                observed=observed,
                solver=mip_solver,
            )
            .solutions[0]
            .states
        )

        assert inferred1 == inferred2

        assert inferred2 == [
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

    @pytest.mark.skipif(not mip_solver, reason="No mip solver installed")
    def test_ip_deterministic_hmm(self):
        hmm = tc.sticky_h0_count_hmm(family="pyomo")

        observed = ["o0"] + ["o1"] * 14
        hidden = (
            ip_inference(hmm=hmm, observed=observed, solver=mip_solver)
            .solutions[0]
            .states
        )
        assert hidden == [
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


def _deterministic_emission_hmm():
    # "x" only emits "a" and "y" only "b"; the chain never leaves its start.
    return HiddenMarkovModel(
        start_probs={"x": 0.6, "y": 0.4},
        transition_probs={("x", "x"): 1.0, ("y", "y"): 1.0},
        emission_probs={("x", "a"): 1.0, ("y", "b"): 1.0},
    )


@pytest.mark.skipif(not or_topas_available, reason="or_topas is not installed")
@pytest.mark.skipif(not mip_solver, reason="No mip solver installed")
@pytest.mark.parametrize("ip_formulation", ["default", "network_flow"])
class Test_or_topas_map_query:
    def options(self, ip_formulation, num_solutions):
        options = dict(
            method="integer_program",
            solver="or_topas",
            solver_options=dict(num_solutions=num_solutions, solver=mip_solver),
        )
        if ip_formulation != "default":
            options["ip_formulation"] = ip_formulation
        return options

    def test_unconstrained_hmm(self, hmm, ip_formulation):
        # Without constraints, the network-flow formulation solved the LP,
        # which or_topas can't enumerate ("unavailable solver").
        results = map_query(
            hmm, evidence=["o0", "o1"], **self.options(ip_formulation, 3)
        )
        assert len(results.solutions) == 3
        log_potentials = [s.log_potential for s in results.solutions]
        assert log_potentials == sorted(log_potentials, reverse=True)

    @pytest.mark.parametrize("observed", [["a", "b"], ["b", "a", "a"]])
    def test_observations_of_probability_zero(self, ip_formulation, observed):
        # The network-flow formulation returned no solution instead.
        with pytest.raises(InsufficientSolutionsError, match="No solutions found"):
            map_query(
                _deterministic_emission_hmm(),
                evidence=observed,
                **self.options(ip_formulation, 2),
            )

    def test_infeasible_constraint(self, chmm1_pyomo, ip_formulation):
        # At least 10 "h0" in 5 time steps.  or_topas raised a bare Exception.
        with pytest.raises(InsufficientSolutionsError, match="infeasible"):
            map_query(
                chmm1_pyomo, evidence=["o0"] * 5, **self.options(ip_formulation, 2)
            )

import pytest

from conin.config import default_mip_solver
from conin.util import try_import

with try_import() as or_topas_available:
    import or_topas.aos as aos  # noqa: F401

from conin import HiddenMarkovModel
from conin.algorithms.map.full_map import fmap_query
from conin.constrained_models import ConstrainedGraphicalModel
from conin.algorithms.map.results import NO_SOLUTION
from conin.constraints.library import state_count


import conin.examples.hidden_markov_model as tc
from conin.tests.optional import needs_mip

mip_solver = default_mip_solver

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
    num_zeros_lb = state_count("h0", at_least=lb).to("oracle")
    num_zeros_ub = state_count("h0", at_most=ub).to("oracle")
    return [num_zeros_lb, num_zeros_ub]


@pytest.fixture
def chmm(hmm, constraints):

    return ConstrainedGraphicalModel(hmm, constraints)


class Test_Inference_ip:

    @needs_mip
    def test_ip(self, chmm, chmm1_pyomo):
        observed = ["o1", "o0", "o0", "o0", "o0", "o0", "o0", "o0", "o0", "o0"]

        inferred1 = (
            fmap_query(chmm, method="a_star", evidence=observed).solutions[0].states
        )

        inferred2 = (
            fmap_query(
                chmm1_pyomo,
                method="integer_program",
                ip_formulation="network_flow",
                evidence=observed,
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
    @needs_mip
    def test_ip_aos_trivial(self, chmm1_pyomo):
        observed = ["o1", "o0", "o0", "o0", "o0", "o0", "o0", "o0", "o0", "o0"]
        solver_options = dict(
            rel_opt_gap=None,
            abs_opt_gap=None,
            solver_options={},
            pool_manager=None,
            solver=mip_solver,
        )
        solver = "or_topas"

        inferred2 = (
            fmap_query(
                chmm1_pyomo,
                method="integer_program",
                ip_formulation="network_flow",
                evidence=observed,
                solver=solver,
                num_solutions=1,
                topas_method="balas",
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
    @needs_mip
    def test_ip_aos_1(self, chmm1_pyomo_aos):
        # this test does not run into the constraints that limit inference
        observed = ["o1", "o0", "o0", "o0", "o0", "o0", "o0", "o0", "o0", "o0"]
        solver_options = dict(
            rel_opt_gap=None,
            abs_opt_gap=None,
            solver_options={},
            pool_manager=None,
            solver=mip_solver,
        )
        solver = "or_topas"
        ip_results = fmap_query(
            chmm1_pyomo_aos,
            method="integer_program",
            ip_formulation="network_flow",
            evidence=observed,
            solver=solver,
            num_solutions=2,
            topas_method="balas",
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
    @needs_mip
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
            rel_opt_gap=None,
            abs_opt_gap=None,
            solver_options={},
            pool_manager=None,
            solver=mip_solver,
        )
        solver = "or_topas"
        ip_results = fmap_query(
            chmm1_pyomo_aos,
            method="integer_program",
            ip_formulation="network_flow",
            evidence=observed,
            solver=solver,
            num_solutions=1,
            topas_method="balas",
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
    @needs_mip
    def test_ip_aos_3(self, chmm2_pyomo_aos):
        # this test does not run into the constraints that limit inference

        # best sol is h0*length
        # second best is h1*length
        # third best is h2, h0*(length-1)
        # fourth best is h1,h2, h0*(length-2)
        # if length > 12, second best can't happen, move sols up one
        observed = ["o1", "o0", "o0", "o0", "o0", "o0", "o0", "o0", "o0", "o0"]
        solver_options = dict(
            rel_opt_gap=None,
            abs_opt_gap=None,
            solver_options={},
            pool_manager=None,
            solver=mip_solver,
        )
        solver = "or_topas"
        ip_results = fmap_query(
            chmm2_pyomo_aos,
            method="integer_program",
            ip_formulation="network_flow",
            evidence=observed,
            solver=solver,
            num_solutions=4,
            topas_method="balas",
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
    @needs_mip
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
            rel_opt_gap=None,
            abs_opt_gap=None,
            solver_options={},
            pool_manager=None,
            solver=mip_solver,
        )
        solver = "or_topas"
        ip_results = fmap_query(
            chmm2_pyomo_aos,
            method="integer_program",
            ip_formulation="network_flow",
            evidence=observed,
            solver=solver,
            num_solutions=4,
            topas_method="balas",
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

    @needs_mip
    def test_ip2(self, chmm, chmm1_pyomo):
        observed = ["o1", "o1", "o1", "o1", "o1", "o1", "o1", "o1", "o1", "o1"]

        inferred1 = (
            fmap_query(chmm, method="a_star", evidence=observed).solutions[0].states
        )

        inferred2 = (
            fmap_query(
                chmm1_pyomo,
                method="integer_program",
                ip_formulation="network_flow",
                evidence=observed,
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

    @needs_mip
    def test_ip_deterministic_hmm(self):
        hmm = tc.sticky_h0_count_hmm(family="pyomo")

        observed = ["o0"] + ["o1"] * 14
        hidden = (
            fmap_query(
                hmm,
                method="integer_program",
                ip_formulation="network_flow",
                evidence=observed,
                solver=mip_solver,
            )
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
@needs_mip
@pytest.mark.parametrize("ip_formulation", ["default", "network_flow"])
class Test_or_topas_fmap_query:
    def options(self, ip_formulation, num_solutions):
        options = dict(
            method="integer_program",
            solver="or_topas",
            num_solutions=num_solutions,
            solver_options=dict(solver=mip_solver),
        )
        if ip_formulation != "default":
            options["ip_formulation"] = ip_formulation
        return options

    def test_unconstrained_hmm(self, hmm, ip_formulation):
        # Without constraints, the network-flow formulation solved the LP,
        # which or_topas can't enumerate ("unavailable solver").
        results = fmap_query(
            hmm, evidence=["o0", "o1"], **self.options(ip_formulation, 3)
        )
        assert len(results.solutions) == 3
        log_potentials = [s.log_potential for s in results.solutions]
        assert log_potentials == sorted(log_potentials, reverse=True)

    @pytest.mark.parametrize("observed", [["a", "b"], ["b", "a", "a"]])
    def test_observations_of_probability_zero(self, ip_formulation, observed):
        results = fmap_query(
            _deterministic_emission_hmm(),
            evidence=observed,
            **self.options(ip_formulation, 2),
        )
        assert results.solutions == ()
        assert results.termination_condition in NO_SOLUTION

    def test_infeasible_constraint(self, chmm1_pyomo, ip_formulation):
        # At least 10 "h0" in 5 time steps.  or_topas raised a bare Exception.
        results = fmap_query(
            chmm1_pyomo, evidence=["o0"] * 5, **self.options(ip_formulation, 2)
        )
        assert results.solutions == ()
        assert results.termination_condition == "infeasible_or_zero_probability"

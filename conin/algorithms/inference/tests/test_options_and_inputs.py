"""Every method rejects the options it does not take, the HMM functions reject
empty observations, ``start`` and ``stop`` mean the same for every method, and
every backend reads the ``default_value`` of a sparse factor."""

import functools
import pytest

import conin.examples.bayesian_network as bex
import conin.examples.dynamic_bayesian_network as dex
import conin.examples.hidden_markov_model as hex_
import conin.examples.markov_network as mex
from conin.config import default_mip_solver
from conin.exceptions import InvalidInputError
from conin.graphical_models import DiscreteFactor, DiscreteMarkovNetwork
from conin.algorithms.inference import map_query
from conin.algorithms.inference.oracle import a_star
from conin.algorithms.inference.pyomo import ip_inference, lp_inference
from conin.algorithms.inference.recursive import recursive_a_star
from conin.algorithms.inference.unconstrained import viterbi
from conin.algorithms.scoring import log_probability_query
from conin.tests.optional import needs_torch
from conin.util import try_import

with try_import() as pytoulbar2_available:
    import pytoulbar2  # noqa: F401


needs_mip_solver = pytest.mark.skipif(
    default_mip_solver is None, reason="No MIP solver installed"
)
needs_toulbar2 = pytest.mark.skipif(
    not pytoulbar2_available, reason="pytoulbar2 not installed"
)

OBSERVED = ["o0", "o0", "o1", "o0", "o0"]
MIP = dict(solver=default_mip_solver)

# ---------------------------------------------------------------------
# Unknown options
# ---------------------------------------------------------------------


def _mn():
    return mex.abc_mn()


def _bn():
    return bex.cancer_bn()


def _dbn():
    return dex.simple1_dbn()


@pytest.mark.parametrize(
    "method,make,kwds",
    [
        pytest.param("integer_program", _mn, MIP, marks=needs_mip_solver, id="ip-mn"),
        pytest.param(
            "integer_program",
            hex_.sticky_hmm,
            dict(ip_formulation="network_flow", evidence=OBSERVED, **MIP),
            marks=needs_mip_solver,
            id="ip-network-flow",
        ),
        pytest.param(
            "integer_program",
            functools.partial(hex_.sticky_h0_count_hmm, family="pyomo"),
            dict(ip_formulation="network_flow", evidence=["o0"] * 12, **MIP),
            marks=needs_mip_solver,
            id="ip-network-flow-constrained",
        ),
        pytest.param("toulbar2", _mn, {}, marks=needs_toulbar2, id="toulbar2-mn"),
        pytest.param("variable_elimination", _mn, {}, id="ve-mn"),
        pytest.param("variable_elimination", _bn, {}, id="ve-bn"),
        pytest.param("variable_elimination", _dbn, dict(stop=1), id="ve-dbn"),
        pytest.param(
            "variable_elimination",
            hex_.sticky_hmm,
            dict(evidence=OBSERVED),
            id="ve-hmm",
        ),
        pytest.param("a_star", hex_.sticky_hmm, dict(evidence=OBSERVED), id="a-star"),
        pytest.param(
            "a_star",
            functools.partial(hex_.sticky_h0_count_hmm, family="oracle"),
            dict(evidence=["o0"] * 12),
            id="a-star-oracle",
        ),
        pytest.param(
            "a_star",
            functools.partial(hex_.sticky_h0_count_hmm, family="recursive"),
            dict(evidence=["o0"] * 12),
            id="a-star-recursive",
        ),
        pytest.param("viterbi", hex_.sticky_hmm, dict(evidence=OBSERVED), id="viterbi"),
        pytest.param(
            "mvr_viterbi",
            hex_.sticky_hmm,
            dict(evidence=OBSERVED),
            marks=needs_torch,
            id="mvr-viterbi",
        ),
    ],
)
def test_unknown_option_raises_type_error(method, make, kwds):
    # variable_elimination and viterbi used to ignore unknown options, and the
    # other methods raised Python's TypeError, which names an internal function.
    with pytest.raises(
        TypeError,
        match=rf"^Unexpected options for map_query\(method='{method}'.*: typo_option$",
    ):
        map_query(make(), method=method, typo_option=1, **kwds)


@pytest.mark.parametrize(
    "method,make,kwds,option",
    [
        pytest.param("integer_program", _mn, MIP, "model", marks=needs_mip_solver),
        pytest.param(
            "integer_program",
            hex_.sticky_hmm,
            dict(ip_formulation="network_flow", evidence=OBSERVED, **MIP),
            "repn",
            marks=needs_mip_solver,
        ),
        pytest.param("toulbar2", _mn, {}, "model", marks=needs_toulbar2),
        pytest.param(
            "a_star",
            functools.partial(hex_.sticky_h0_count_hmm, family="oracle"),
            dict(evidence=["o0"] * 12),
            "oracle",
        ),
        pytest.param("a_star", hex_.sticky_hmm, dict(evidence=OBSERVED), "observed"),
        pytest.param(
            "mvr_viterbi",
            hex_.sticky_hmm,
            dict(evidence=OBSERVED),
            "observed",
            marks=needs_torch,
        ),
    ],
)
def test_option_named_like_an_internal_argument_is_unexpected(
    method, make, kwds, option
):
    # The names of the arguments that a method passes to its solver are not
    # options either; they raised "got multiple values for argument".
    with pytest.raises(TypeError, match=rf"^Unexpected options for .*: {option}$"):
        map_query(make(), method=method, **{option: 1}, **kwds)


@pytest.mark.parametrize(
    "method,kwds",
    [
        pytest.param("integer_program", MIP, marks=needs_mip_solver),
        pytest.param("toulbar2", {}, marks=needs_toulbar2),
        pytest.param("variable_elimination", {}),
    ],
)
@pytest.mark.parametrize("option", ["prune_network", "create_MN"])
@pytest.mark.parametrize("value", [False, True])
def test_removed_options_raise_type_error(method, kwds, option, value):
    # These options were accepted with False and raised RuntimeError with
    # True; they are gone.
    with pytest.raises(TypeError, match=option):
        map_query(_bn(), method=method, **{option: value}, **kwds)


def test_log_probability_query_unknown_option_raises_type_error():
    with pytest.raises(TypeError, match="typo_option"):
        log_probability_query(
            _bn(), {"Cancer": 1}, method="variable_elimination", typo_option=1
        )


@pytest.mark.parametrize(
    "method,kwds",
    [
        pytest.param("integer_program", MIP, marks=needs_mip_solver),
        pytest.param("toulbar2", {}, marks=needs_toulbar2),
        pytest.param("variable_elimination", {}),
    ],
)
def test_solution_with_fixed_is_removed(method, kwds):
    # It was a synonym of solution_with_evidence (for the integer program,
    # it returned the fixed indicator variables instead of the evidence).
    with pytest.raises(TypeError, match="solution_with_fixed"):
        map_query(
            _mn(), method=method, evidence={"A": 0}, solution_with_fixed=True, **kwds
        )


# ---------------------------------------------------------------------
# Empty observations
# ---------------------------------------------------------------------


@pytest.mark.parametrize(
    "search,make",
    [
        (viterbi, hex_.sticky_hmm),
        (a_star, hex_.sticky_hmm),
        (
            recursive_a_star,
            functools.partial(hex_.sticky_h0_count_hmm, family="recursive"),
        ),
        (lp_inference, hex_.sticky_hmm),
        (ip_inference, functools.partial(hex_.sticky_h0_count_hmm, family="pyomo")),
    ],
    ids=["viterbi", "a_star", "recursive_a_star", "lp_inference", "ip_inference"],
)
def test_hmm_functions_reject_empty_observations(search, make):
    # viterbi, a_star and recursive_a_star raised IndexError.
    with pytest.raises(InvalidInputError, match="must not be empty"):
        search(hmm=make(), observed=[])


# ---------------------------------------------------------------------
# start and stop mean the same for every HMM method
# ---------------------------------------------------------------------

HMM_METHODS = [
    pytest.param("integer_program", MIP, marks=needs_mip_solver, id="ip"),
    pytest.param(
        "integer_program",
        dict(ip_formulation="network_flow", **MIP),
        marks=needs_mip_solver,
        id="ip-network-flow",
    ),
    pytest.param("toulbar2", {}, marks=needs_toulbar2, id="toulbar2"),
    pytest.param("variable_elimination", {}, id="ve"),
    pytest.param("viterbi", {}, id="viterbi"),
    pytest.param("a_star", {}, id="a-star"),
    pytest.param("mvr_viterbi", {}, marks=needs_torch, id="mvr-viterbi"),
]


@pytest.mark.parametrize("method,kwds", HMM_METHODS)
@pytest.mark.parametrize("evidence", [OBSERVED, dict(enumerate(OBSERVED))])
def test_hmm_stop_drops_the_later_observations(method, kwds, evidence):
    # viterbi, a_star and network flow ignored stop, and for mvr_viterbi it
    # had to cover every observation.
    hmm = hex_.sticky_hmm()
    if method == "mvr_viterbi" and isinstance(evidence, dict):
        # mvr_viterbi reads a dict as sparse observations; see below.
        evidence = OBSERVED
    results = map_query(hmm, method=method, evidence=evidence, stop=2, **kwds)
    expected = map_query(hmm, method="viterbi", evidence=OBSERVED[:3])
    states = results.solution.states
    if isinstance(states, dict):
        assert list(states) == [0, 1, 2]
        states = list(states.values())
    assert states == expected.solution.states
    assert results.solution.log_potential == pytest.approx(
        expected.solution.log_potential
    )


@pytest.mark.parametrize("method,kwds", HMM_METHODS)
def test_hmm_stop_past_the_last_observation_raises(method, kwds):
    with pytest.raises(InvalidInputError, match="past the last observation"):
        map_query(
            hex_.sticky_hmm(),
            method=method,
            evidence=OBSERVED,
            stop=len(OBSERVED),
            **kwds,
        )


@needs_torch
def test_mvr_viterbi_sparse_observations_may_stop_after_the_last_one():
    results = map_query(
        hex_.sticky_hmm(), method="mvr_viterbi", evidence={0: "o0", 2: "o1"}, stop=4
    )
    assert list(results.solution.states) == [0, 1, 2, 3, 4]


@pytest.mark.parametrize("method,kwds", HMM_METHODS)
def test_hmm_start_must_be_zero(method, kwds):
    # viterbi, a_star and network flow ignored start.
    with pytest.raises(InvalidInputError, match="only be unrolled from start=0"):
        map_query(hex_.sticky_hmm(), method=method, evidence=OBSERVED, start=1, **kwds)


@pytest.mark.parametrize(
    "method,kwds",
    [
        pytest.param("integer_program", MIP, marks=needs_mip_solver),
        pytest.param("toulbar2", {}, marks=needs_toulbar2),
        pytest.param("variable_elimination", {}),
    ],
)
def test_dbn_start_must_be_zero(method, kwds):
    with pytest.raises(InvalidInputError, match="only be unrolled from start=0"):
        map_query(_dbn(), method=method, start=1, stop=3, **kwds)


DBN_METHODS = [
    pytest.param("integer_program", MIP, marks=needs_mip_solver),
    pytest.param("toulbar2", {}, marks=needs_toulbar2),
    pytest.param("variable_elimination", {}),
]


@pytest.mark.parametrize("method,kwds", DBN_METHODS)
def test_dbn_stop_defaults_to_the_last_evidence_time(method, kwds):
    # Without stop, a DBN query was unrolled over 0..1, and evidence at a
    # later time raised InvalidInputError ("Unknown evidence variable").
    evidence = {("B", t): 0 for t in range(4)}
    results = map_query(_dbn(), method=method, evidence=evidence, **kwds)
    expected = map_query(_dbn(), method=method, evidence=evidence, stop=3, **kwds)
    assert results.solution.states == expected.solution.states
    assert sorted(results.solution.states) == [("A", t) for t in range(4)]


def test_dbn_stop_defaults_to_the_last_query_variable_time():
    results = map_query(_dbn(), method="variable_elimination", variables=[("A", 2)])
    assert list(results.solution.states) == [("A", 2)]


@pytest.mark.parametrize("method,kwds", DBN_METHODS)
def test_dbn_stop_defaults_to_1(method, kwds):
    results = map_query(_dbn(), method=method, evidence={("B", 0): 0}, **kwds)
    assert sorted(results.solution.states) == [("A", 0), ("A", 1), ("B", 1)]


# ---------------------------------------------------------------------
# Sparse factors with a default_value
# ---------------------------------------------------------------------


def _sparse_mn():
    """A Markov network whose factors list only some assignments.

    The missing assignments have the weight ``default_value``, so the MAP
    assignment ``A=1, B=0`` (weight ``3 * 5``) uses defaults of both factors.
    """
    return DiscreteMarkovNetwork(
        states={"A": [0, 1, 2], "B": [0, 1, 2]},
        factors=[
            DiscreteFactor(nodes=["A"], values={0: 1}, default_value=3),
            DiscreteFactor(nodes=["A", "B"], values={(1, 0): 5}, default_value=1),
        ],
    )


@pytest.mark.parametrize(
    "method,kwds",
    [
        pytest.param("integer_program", MIP, marks=needs_mip_solver),
        pytest.param("toulbar2", {}, marks=needs_toulbar2),
        pytest.param("variable_elimination", {}),
    ],
)
def test_sparse_factors_use_their_default_value(method, kwds):
    # The integer program dropped the missing assignments (no solution), and
    # toulbar2 raised KeyError while writing its UAI file.
    results = map_query(_sparse_mn(), method=method, **kwds)
    assert results.solution.states == {"A": 1, "B": 0}

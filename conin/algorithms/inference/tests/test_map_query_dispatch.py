"""Tests of the map_query dispatch: normalisation, method -> representation kind,
one solver per representation class, and the errors."""

import functools
import importlib

import munch
import pytest

import conin.examples.bayesian_network as bex
import conin.examples.dynamic_bayesian_network as dex
import conin.examples.hidden_markov_model as hex_
import conin.examples.markov_network as mex
from conin.config import default_mip_solver
from conin.constrained_models import ConstrainedGraphicalModel

from conin.exceptions import InvalidInputError
from conin.graphical_models.assignments import as_sequence
from conin.algorithms.inference import map_query
from conin.algorithms.inference.oracle import a_star
from conin.algorithms.inference.recursive import recursive_a_star
from conin.algorithms.inference.unconstrained import viterbi
from conin.representations.variable_elimination import (
    VariableEliminationBNRepresentation,
    VariableEliminationDBNRepresentation,
    VariableEliminationHMMRepresentation,
    VariableEliminationMNRepresentation,
    VariableEliminationRepresentation,
)
from conin.representations.matvec import MatVecHMMRepresentation
from conin.representations.mvr import MVRHMMRepresentation
from conin.representations.oracle import OracleHMMRepresentation
from conin.representations.pyomo import (
    PyomoBNRepresentation,
    PyomoFactorRepresentation,
    PyomoDBNRepresentation,
    PyomoHMMRepresentation,
    PyomoMNRepresentation,
    PyomoNetworkFlowHMMRepresentation,
    PyomoStrictlyFeasibleBNRepresentation,
    PyomoStrictlyFeasibleDBNRepresentation,
    PyomoStrictlyFeasibleFactorRepresentation,
    PyomoStrictlyFeasibleHMMRepresentation,
    PyomoStrictlyFeasibleMNRepresentation,
)
from conin.representations.recursive import RecursiveHMMRepresentation
from conin.representations.toulbar2 import (
    Toulbar2BNRepresentation,
    Toulbar2FactorRepresentation,
    Toulbar2DBNRepresentation,
    Toulbar2HMMRepresentation,
    Toulbar2MNRepresentation,
)
from conin.util import try_import
from conin.algorithms.inference.pyomo import NetworkFlowSolution
from conin.algorithms.inference.results import MapSolution
from conin.tests.optional import needs_mip
from conin.examples.tests.builders import in_family, in_family_of

with try_import() as pytoulbar2_available:
    import pytoulbar2  # noqa: F401

mq = importlib.import_module("conin.algorithms.inference.query")

skipif_toulbar2_not_available = pytest.mark.skipif(
    not pytoulbar2_available, reason="pytoulbar2 not installed"
)

OBSERVED = ["o0", "o0", "o1", "o0", "o0"]


def _cmodel(kind):
    return {
        "mn": lambda: ConstrainedGraphicalModel(mex.abc_mn()),
        "bn": lambda: ConstrainedGraphicalModel(bex.cancer_bn()),
        "dbn": lambda: ConstrainedGraphicalModel(dex.simple1_dbn()),
        "hmm": lambda: ConstrainedGraphicalModel(hex_.sticky_hmm()),
    }[kind]()


# ---------------------------------------------------------------------
# Normalisation
# ---------------------------------------------------------------------


@pytest.mark.parametrize(
    "model",
    [
        lambda: mex.abc_mn(),
        lambda: bex.cancer_bn(),
        lambda: dex.simple1_dbn(),
        hex_.sticky_hmm,
    ],
    ids=["mn", "bn", "dbn", "hmm"],
)
def test_bare_models_are_wrapped_with_no_constraints(model):
    pgm = model()
    cmodel = ConstrainedGraphicalModel.ensure(pgm)
    assert type(cmodel) is ConstrainedGraphicalModel
    assert cmodel.model is pgm and cmodel.model_type is type(pgm)
    assert cmodel.constraints == ()


def test_constrained_models_are_used_as_they_are():
    cmodel = in_family(hex_.sticky_h0_count_hmm(), "oracle")
    assert ConstrainedGraphicalModel.ensure(cmodel) is cmodel


@pytest.mark.parametrize("model", ["not_a_model", 3, object()])
@pytest.mark.parametrize("method", list(mq.METHODS))
def test_unsupported_model_type_raises_type_error(model, method):
    with pytest.raises(TypeError, match="expects a conin graphical model"):
        map_query(model, method=method, evidence=["o0"])


def test_unknown_method_raises_value_error():
    with pytest.raises(InvalidInputError, match="Unsupported inference type: bogus"):
        map_query(hex_.sticky_hmm(), method="bogus", evidence=OBSERVED)


# ---------------------------------------------------------------------
# method -> representation kind
# ---------------------------------------------------------------------


@pytest.mark.parametrize(
    "method,options,kind",
    [
        ("integer_program", {}, "pyomo"),
        ("integer_program", {"ip_formulation": None}, "pyomo"),
        ("integer_program", {"ip_formulation": "markov_network"}, "pyomo"),
        (
            "integer_program",
            {"ip_formulation": "strictly_feasible"},
            "pyomo_strictly_feasible",
        ),
        ("integer_program", {"ip_formulation": "network_flow"}, "pyomo_network_flow"),
        ("toulbar2", {}, "toulbar2"),
        ("variable_elimination", {}, "variable_elimination"),
        ("a_star", {}, "oracle"),
        ("viterbi", {}, "matvec"),
        ("mvr_viterbi", {}, "mvr"),
    ],
)
def test_method_to_representation_kind(method, options, kind):
    options = dict(options)
    assert mq._representation_kind(method, _cmodel("hmm"), options) == kind
    # ip_formulation is consumed: it never reaches the solver.
    assert "ip_formulation" not in options


@pytest.mark.parametrize(
    "cmodel,kind",
    [
        (functools.partial(in_family_of, hex_.sticky_h0_count_hmm, "oracle"), "oracle"),
        (lambda: ConstrainedGraphicalModel(hex_.sticky_hmm()), "oracle"),
        (
            functools.partial(in_family_of, hex_.sticky_h0_count_hmm, "recursive"),
            "recursive",
        ),
    ],
    ids=["oracle", "none", "recursive"],
)
def test_a_star_kind_depends_on_the_constraint_family(cmodel, kind):
    assert mq._representation_kind("a_star", cmodel(), {}) == kind


def test_unknown_ip_formulation_raises_value_error():
    with pytest.raises(
        InvalidInputError, match="Unexpected ip_formulation value: 'bogus'"
    ):
        map_query(
            hex_.sticky_hmm(),
            method="integer_program",
            evidence=OBSERVED,
            ip_formulation="bogus",
        )


@pytest.mark.parametrize(
    "model,kind,kwds,params",
    [
        ("mn", "pyomo", {}, {}),
        ("bn", "toulbar2", {}, {}),
        ("dbn", "pyomo", {}, dict(start=0, stop=1)),
        ("dbn", "toulbar2", dict(stop=3), dict(start=0, stop=3)),
        ("dbn", "variable_elimination", dict(start=1, stop=3), dict(start=1, stop=3)),
        ("hmm", "pyomo", dict(evidence=OBSERVED), dict(start=0, stop=4)),
        ("hmm", "toulbar2", dict(evidence=OBSERVED, stop=2), dict(start=0, stop=2)),
        (
            "hmm",
            "variable_elimination",
            dict(evidence=OBSERVED, stop=2),
            dict(start=0, stop=2),
        ),
        ("hmm", "variable_elimination", dict(evidence=OBSERVED), dict(start=0, stop=4)),
        ("hmm", "pyomo_network_flow", dict(evidence=OBSERVED), {}),
        ("hmm", "oracle", dict(evidence=OBSERVED, stop=2), {}),
        ("hmm", "matvec", dict(evidence=OBSERVED), {}),
        ("hmm", "mvr", dict(evidence=OBSERVED, stop=2), {}),
    ],
)
def test_structure_params(model, kind, kwds, params):
    kwds = dict(dict(evidence=None, start=0, stop=None), **kwds)
    observed = kwds.pop("evidence")
    if model == "hmm":
        # As in map_query: the HMM's stop is set from the observations first.
        kwds["start"], kwds["stop"], _ = mq._hmm_time_range(observed, **kwds)
    assert mq._structure_params(kind, _cmodel(model), nodes=(), **kwds) == params


@pytest.mark.parametrize(
    "stop,expected", [(None, (0, 4, OBSERVED)), (2, (0, 2, OBSERVED[:3]))]
)
def test_hmm_time_range(stop, expected):
    assert mq._hmm_time_range(OBSERVED, 0, stop) == expected


def test_hmm_time_range_of_sparse_observations():
    assert mq._hmm_time_range(None, 0, 7) == (0, 7, None)


def test_hmm_time_range_stop_past_the_observations():
    with pytest.raises(InvalidInputError, match="past the last observation"):
        mq._hmm_time_range(OBSERVED, 0, len(OBSERVED))


# ---------------------------------------------------------------------
# One solver per backend, and one per HMM algorithm
# ---------------------------------------------------------------------

# Each representation class and the class of the overload that solves it:
# the MN/BN/DBN representations of a factor backend share its base class's
# overload; the HMM representations have their own.
OVERLOADS = {
    PyomoMNRepresentation: PyomoFactorRepresentation,
    PyomoBNRepresentation: PyomoFactorRepresentation,
    PyomoDBNRepresentation: PyomoFactorRepresentation,
    PyomoHMMRepresentation: PyomoHMMRepresentation,
    PyomoStrictlyFeasibleMNRepresentation: PyomoStrictlyFeasibleFactorRepresentation,
    PyomoStrictlyFeasibleBNRepresentation: PyomoStrictlyFeasibleFactorRepresentation,
    PyomoStrictlyFeasibleDBNRepresentation: PyomoStrictlyFeasibleFactorRepresentation,
    PyomoStrictlyFeasibleHMMRepresentation: PyomoStrictlyFeasibleHMMRepresentation,
    PyomoNetworkFlowHMMRepresentation: PyomoNetworkFlowHMMRepresentation,
    Toulbar2MNRepresentation: Toulbar2FactorRepresentation,
    Toulbar2BNRepresentation: Toulbar2FactorRepresentation,
    Toulbar2DBNRepresentation: Toulbar2FactorRepresentation,
    Toulbar2HMMRepresentation: Toulbar2HMMRepresentation,
    VariableEliminationMNRepresentation: VariableEliminationRepresentation,
    VariableEliminationBNRepresentation: VariableEliminationRepresentation,
    VariableEliminationDBNRepresentation: VariableEliminationRepresentation,
    VariableEliminationHMMRepresentation: VariableEliminationHMMRepresentation,
    MatVecHMMRepresentation: MatVecHMMRepresentation,
    OracleHMMRepresentation: OracleHMMRepresentation,
    RecursiveHMMRepresentation: RecursiveHMMRepresentation,
    MVRHMMRepresentation: MVRHMMRepresentation,
}


@pytest.mark.parametrize("cls", list(OVERLOADS), ids=lambda cls: cls.__name__)
def test_each_representation_class_has_the_overload_of_its_backend(cls):
    method = mq._solve_map_query.resolve(cls, munch.Munch)
    assert method.__annotations__["repn"] is OVERLOADS[cls]


def test_no_overload_for_other_objects():
    with pytest.raises(TypeError):
        mq._solve_map_query.resolve(object, munch.Munch)


@pytest.mark.parametrize(
    "model,kind,kwds,cls",
    [
        ("mn", "pyomo", {}, PyomoMNRepresentation),
        ("bn", "pyomo", {}, PyomoBNRepresentation),
        ("dbn", "pyomo", {}, PyomoDBNRepresentation),
        ("hmm", "pyomo", dict(stop=4), PyomoHMMRepresentation),
        ("mn", "pyomo_strictly_feasible", {}, PyomoStrictlyFeasibleMNRepresentation),
        ("bn", "pyomo_strictly_feasible", {}, PyomoStrictlyFeasibleBNRepresentation),
        (
            "dbn",
            "pyomo_strictly_feasible",
            {},
            PyomoStrictlyFeasibleDBNRepresentation,
        ),
        (
            "hmm",
            "pyomo_strictly_feasible",
            dict(stop=4),
            PyomoStrictlyFeasibleHMMRepresentation,
        ),
        ("hmm", "pyomo_network_flow", {}, PyomoNetworkFlowHMMRepresentation),
        ("mn", "toulbar2", {}, Toulbar2MNRepresentation),
        ("bn", "toulbar2", {}, Toulbar2BNRepresentation),
        ("dbn", "toulbar2", {}, Toulbar2DBNRepresentation),
        ("hmm", "toulbar2", dict(stop=4), Toulbar2HMMRepresentation),
        ("mn", "variable_elimination", {}, VariableEliminationMNRepresentation),
        ("bn", "variable_elimination", {}, VariableEliminationBNRepresentation),
        ("dbn", "variable_elimination", {}, VariableEliminationDBNRepresentation),
        (
            "hmm",
            "variable_elimination",
            dict(stop=4),
            VariableEliminationHMMRepresentation,
        ),
        ("hmm", "matvec", {}, MatVecHMMRepresentation),
        ("hmm", "oracle", {}, OracleHMMRepresentation),
        ("hmm", "recursive", {}, RecursiveHMMRepresentation),
        ("hmm", "mvr", {}, MVRHMMRepresentation),
    ],
)
def test_each_representation_kind_builds_its_class(model, kind, kwds, cls):
    repn = _cmodel(model).representation(kind, **kwds)
    assert type(repn) is cls
    assert cls in OVERLOADS


def _query(**kwds):
    q = munch.Munch(
        variables=None,
        evidence=None,
        timing=False,
        start=0,
        stop=None,
        options={},
    )
    q.update(kwds)
    q.setdefault("model", None)
    # map_query also passes the HMM observations as a list.
    if isinstance(q.evidence, (list, tuple, dict)) and "observed" not in kwds:
        q.observed = as_sequence(q.evidence)
    return q


@needs_mip
@pytest.mark.parametrize(
    "model,kwds,expected",
    [
        ("mn", {}, {"A": 2, "B": 2, "C": 1}),
        ("dbn", {}, None),
    ],
)
def test_pyomo_overloads_solve(model, kwds, expected):
    cmodel = _cmodel(model)
    repn = cmodel.representation("pyomo")
    results = mq._solve_map_query(
        repn, _query(options=dict(solver=default_mip_solver), **kwds)
    )
    reference = map_query(cmodel, method="integer_program", solver=default_mip_solver)
    assert results.solution.states == reference.solution.states
    if expected is not None:
        assert results.solution.states == expected


@skipif_toulbar2_not_available
def test_toulbar2_hmm_overload_solves():
    cmodel = _cmodel("hmm")
    repn = cmodel.representation("toulbar2", start=0, stop=4)
    results = mq._solve_map_query(repn, _query(model=cmodel.model, evidence=OBSERVED))
    assert results.solution.states == ["h0"] * 5


def test_matvec_overload_is_viterbi():
    hmm = hex_.sticky_hmm()
    results = mq._solve_map_query(
        ConstrainedGraphicalModel(hmm).representation("matvec"),
        _query(evidence=OBSERVED),
    )
    assert results.solutions == viterbi(observed=OBSERVED, hmm=hmm).solutions


def test_oracle_overload_is_a_star():
    cmodel = in_family(hex_.sticky_h0_count_hmm(), "oracle")
    observed = ["o0"] * 12
    results = mq._solve_map_query(
        cmodel.representation("oracle"),
        _query(evidence=observed, options=dict(num_solutions=2)),
    )
    reference = a_star(observed=observed, hmm=cmodel, num_solutions=2)
    assert results.solutions == reference.solutions


def test_recursive_overload_is_recursive_a_star():
    cmodel = in_family(hex_.sticky_h0_count_hmm(), "recursive")
    observed = ["o0"] * 12
    results = mq._solve_map_query(
        cmodel.representation("recursive"), _query(evidence=observed)
    )
    reference = recursive_a_star(hmm=cmodel, observed=observed)
    assert [s.states for s in results.solutions] == [
        s.states for s in reference.solutions
    ]


# ---------------------------------------------------------------------
# Errors from the registry (method does not support the model or family)
# ---------------------------------------------------------------------


@pytest.mark.parametrize("method", ["viterbi", "a_star", "mvr_viterbi"])
@pytest.mark.parametrize(
    "model",
    [
        lambda: mex.abc_mn(),
        lambda: bex.cancer_bn(),
        lambda: dex.simple1_dbn(),
    ],
    ids=["mn", "bn", "dbn"],
)
def test_hmm_only_methods_on_other_models_raise_invalid_input(method, model):
    with pytest.raises(InvalidInputError, match="No .* representation is available"):
        map_query(model(), method=method)


@pytest.mark.parametrize(
    "method,cmodel",
    [
        (
            "viterbi",
            functools.partial(in_family_of, hex_.sticky_h0_count_hmm, "oracle"),
        ),
        ("a_star", functools.partial(hex_.sticky_h0_count_hmm, family="pyomo")),
        (
            "toulbar2",
            functools.partial(in_family_of, hex_.sticky_h0_count_hmm, "oracle"),
        ),
        (
            "integer_program",
            functools.partial(in_family_of, hex_.sticky_h0_count_hmm, "oracle"),
        ),
        (
            "variable_elimination",
            functools.partial(hex_.sticky_h0_count_hmm, family="pyomo"),
        ),
        (
            "mvr_viterbi",
            functools.partial(in_family_of, hex_.sticky_h0_count_hmm, "oracle"),
        ),
    ],
)
def test_unsupported_constraint_family_raises_invalid_input(method, cmodel):
    with pytest.raises(InvalidInputError, match="No .* representation is available"):
        map_query(cmodel(), method=method, evidence=["o0"] * 12)


def test_network_flow_on_a_markov_network_raises_invalid_input():
    with pytest.raises(InvalidInputError, match="'pyomo_network_flow'"):
        map_query(
            mex.abc_mn(),
            method="integer_program",
            ip_formulation="network_flow",
        )


@needs_mip
@pytest.mark.parametrize("ip_formulation", ["markov_network", "strictly_feasible"])
def test_ip_formulation_is_accepted_for_every_model(ip_formulation):
    # ip_formulation used to reach the solver (TypeError) on MN/BN/DBN.
    results = map_query(
        mex.abc_mn(),
        method="integer_program",
        ip_formulation=ip_formulation,
        solver=default_mip_solver,
    )
    assert results.solution.states == {"A": 2, "B": 2, "C": 1}


# ---------------------------------------------------------------------
# HMM evidence
# ---------------------------------------------------------------------


@pytest.mark.parametrize("evidence", [None, "o0o0", {"o0", "o1"}])
@pytest.mark.parametrize("method", list(mq.METHODS))
def test_hmm_evidence_must_be_a_list_tuple_or_dict(method, evidence):
    # Viterbi and A* used to return None, the solvers raised AssertionError
    # or TypeError.
    with pytest.raises(InvalidInputError, match="a list, a tuple or a dict"):
        map_query(hex_.sticky_hmm(), method=method, evidence=evidence)


@pytest.mark.parametrize(
    "evidence,match",
    [
        ([], "must not be empty"),
        ({}, "must not be empty"),
        ({0: "o0", 2: "o1"}, "keyed by the times 0..T-1"),
        ({1: "o0", 2: "o1"}, "keyed by the times 0..T-1"),
    ],
)
@pytest.mark.parametrize("method", [m for m in mq.METHODS if m != "mvr_viterbi"])
def test_hmm_evidence_dict_must_be_keyed_by_every_time(method, evidence, match):
    # A sparse dict raised KeyError, an empty one IndexError or AssertionError.
    # (mvr_viterbi reads a sparse {time: label} dict itself.)
    with pytest.raises(InvalidInputError, match=match):
        map_query(hex_.sticky_hmm(), method=method, evidence=evidence)


def _hmm_method_params():
    return [
        pytest.param("viterbi", {}),
        pytest.param("a_star", {}),
        pytest.param(
            "integer_program",
            dict(solver=default_mip_solver),
            marks=needs_mip,
        ),
        pytest.param("toulbar2", {}, marks=skipif_toulbar2_not_available),
        pytest.param("variable_elimination", {}),
    ]


@pytest.mark.parametrize("method,solver", _hmm_method_params())
def test_hmm_tuple_evidence_is_read_like_a_list(method, solver):
    hmm = hex_.sticky_hmm()
    as_list = map_query(hmm, method=method, evidence=OBSERVED, **solver)
    as_tuple = map_query(hmm, method=method, evidence=tuple(OBSERVED), **solver)
    assert as_tuple.solution.states == as_list.solution.states
    assert isinstance(as_tuple.solution.states, list)


@pytest.mark.parametrize(
    "method,solver",
    [p for p in _hmm_method_params() if p.values[0] not in ("viterbi", "a_star")],
)
@pytest.mark.parametrize("dict_evidence", [False, True])
def test_hmm_stop_limits_the_query(method, solver, dict_evidence):
    # variable_elimination ignored stop and always used every observation.
    hmm = hex_.sticky_hmm()
    observed = ["o0", "o0", "o1", "o1", "o1", "o0"]
    evidence = dict(enumerate(observed)) if dict_evidence else observed
    short = map_query(hmm, method=method, evidence=observed[:3], **solver)
    results = map_query(hmm, method=method, evidence=evidence, stop=2, **solver)
    expected = short.solution.states
    if dict_evidence:
        expected = dict(enumerate(expected))
    assert results.solution.states == expected


@pytest.mark.parametrize(
    "method,solver",
    [p for p in _hmm_method_params() if p.values[0] not in ("viterbi", "a_star")],
)
def test_hmm_stop_past_the_last_observation(method, solver):
    # It raised KeyError (integer_program, toulbar2) or was ignored
    # (variable_elimination).
    with pytest.raises(InvalidInputError, match="past the last observation"):
        map_query(
            hex_.sticky_hmm(),
            method=method,
            evidence=OBSERVED,
            stop=len(OBSERVED),
            **solver,
        )


# ---------------------------------------------------------------------
# Behaviour of the uniform dispatch
# ---------------------------------------------------------------------


@pytest.mark.parametrize("evidence", [OBSERVED, dict(enumerate(OBSERVED))])
def test_viterbi_on_an_unconstrained_constrained_hmm(evidence):
    # It raised TypeError (there was no overload for constrained HMMs).
    hmm = hex_.sticky_hmm()
    cmodel = ConstrainedGraphicalModel(hmm)
    results = map_query(cmodel, method="viterbi", evidence=evidence)
    reference = map_query(hmm, method="viterbi", evidence=evidence)
    assert results.solutions == reference.solutions


@pytest.mark.parametrize("dict_evidence", [False, True])
def test_a_star_with_recursive_constraints_runs_recursive_a_star(dict_evidence):
    # It raised InvalidInputError (no "oracle" representation).
    cmodel = in_family(hex_.sticky_h0_count_hmm(), "recursive")
    observed = ["o0"] * 15
    evidence = dict(enumerate(observed)) if dict_evidence else observed
    results = map_query(cmodel, method="a_star", evidence=evidence, num_solutions=2)
    reference = recursive_a_star(hmm=cmodel, observed=observed, num_solutions=2)
    hidden = [s.states for s in reference.solutions]
    if dict_evidence:
        hidden = [dict(enumerate(h)) for h in hidden]
    assert [s.states for s in results.solutions] == hidden
    assert results.solution is results.solutions[0]
    assert results.termination_condition == reference.termination_condition
    assert results.solution.states == (
        dict(enumerate(["h1"] * 3 + ["h0"] * 12))
        if dict_evidence
        else ["h1"] * 3 + ["h0"] * 12
    )
    # The same answer as A* with the equivalent oracle constraints
    oracle = map_query(
        in_family(hex_.sticky_h0_count_hmm(), "oracle"),
        method="a_star",
        evidence=evidence,
    )
    assert oracle.solution.states == results.solution.states


def test_a_star_with_recursive_constraints_and_no_solution():
    cmodel = in_family(hex_.sticky_h0_count_hmm(), "recursive")
    results = map_query(cmodel, method="a_star", evidence=["o0"] * 5)
    assert results.solution is None
    assert results.solutions == ()
    assert results.termination_condition == "infeasible_or_zero_probability"


@needs_mip
@pytest.mark.parametrize(
    "model",
    [hex_.sticky_hmm, lambda: ConstrainedGraphicalModel(hex_.sticky_hmm())],
    ids=["bare", "constrained-empty"],
)
def test_network_flow_without_constraints_uses_the_lp_path(model):
    # A constrained HMM with no constraints used the IP path (which also
    # returns solution.variables); the empty wrapper is now transparent.
    results = map_query(
        model(),
        method="integer_program",
        evidence=OBSERVED,
        ip_formulation="network_flow",
        solver=default_mip_solver,
    )
    assert results.solution.states == ["h0"] * 5
    assert type(results.solution) is MapSolution  # the LP path: no variables


@needs_mip
def test_network_flow_with_constraints_uses_the_ip_path():
    results = map_query(
        hex_.sticky_h0_count_hmm(family="pyomo"),
        method="integer_program",
        evidence=["o0"] * 15,
        ip_formulation="network_flow",
        solver=default_mip_solver,
    )
    assert results.solution.states.count("h0") in (10, 11, 12)
    assert (
        isinstance(results.solution, NetworkFlowSolution) and results.solution.variables
    )


@pytest.mark.parametrize(
    "method,solver",
    [
        pytest.param(
            "integer_program",
            dict(solver=default_mip_solver),
            marks=needs_mip,
        ),
        pytest.param("toulbar2", {}, marks=skipif_toulbar2_not_available),
        pytest.param("variable_elimination", {}),
    ],
)
def test_dbn_stop_defaults_to_one(method, solver):
    # integer_program and toulbar2 raised TypeError for stop=None.
    dbn = dex.simple1_dbn()
    results = map_query(dbn, method=method, **solver)
    explicit = map_query(dbn, method=method, stop=1, **solver)
    assert results.solution.states == explicit.solution.states
    assert {t for _, t in results.solution.states} == {0, 1}


@pytest.mark.parametrize(
    "method,solver",
    _hmm_method_params()
    + [
        pytest.param(
            "integer_program",
            dict(solver=default_mip_solver, ip_formulation="network_flow"),
            marks=needs_mip,
            id="network_flow",
        )
    ],
)
@pytest.mark.parametrize("observation", ["o0", "o1"])
@pytest.mark.parametrize("dict_evidence", [False, True])
def test_hmm_with_one_observation(method, solver, observation, dict_evidence):
    # integer_program, toulbar2 and variable_elimination raised a bare
    # AssertionError from create_bn_from_dbn (stop == start == 0), and the
    # network-flow IP was infeasible (its flow at t = 0 went to the time-1
    # edges instead of the sink).
    hmm = hex_.sticky_hmm()
    evidence = {0: observation} if dict_evidence else [observation]
    results = map_query(hmm, method=method, evidence=evidence, **solver)
    expected = viterbi(observed=[observation], hmm=hmm).solution.states
    if dict_evidence:
        expected = dict(enumerate(expected))
    assert results.solution.states == expected


@pytest.mark.parametrize(
    "method,solver",
    [p for p in _hmm_method_params() if p.values[0] not in ("viterbi", "a_star")],
)
def test_dbn_with_one_time_step(method, solver):
    dbn = dex.simple1_dbn()
    results = map_query(dbn, method=method, stop=0, **solver)
    assert sorted(results.solution.states) == [("A", 0), ("B", 0)]
    # P(A0 = 0) = 0.9, P(B0 = 1 | A0 = 0) = 0.8
    assert results.solution.states == {("A", 0): 0, ("B", 0): 1}


@pytest.mark.parametrize("kind", ["pyomo", "toulbar2", "variable_elimination"])
@pytest.mark.parametrize("model", ["dbn", "hmm"])
def test_unrolling_from_a_later_start_is_refused(kind, model):
    # create_bn_from_dbn(start > 0) failed with an AttributeError for every
    # DBN with a transition CPD.
    with pytest.raises(InvalidInputError, match="only be unrolled from start=0"):
        _cmodel(model).representation(kind, start=1, stop=3)

"""Tests for the "pyomo", "pyomo_strictly_feasible" and "pyomo_network_flow" representations."""

import munch
import pyomo.environ as pyo
import pytest

import conin.examples.bayesian_network as bex
import conin.examples.dynamic_bayesian_network as dex
import conin.examples.hidden_markov_model as hex_
import conin.examples.markov_network as mex
from conin.constrained_models import ConstrainedGraphicalModel
from conin.constraints import pyomo_constraint_fn, toulbar2_constraint_fn
from conin.exceptions import InvalidInputError
from conin.graphical_models import (
    DiscreteBayesianNetwork,
    DiscreteMarkovNetwork,
    DynamicDiscreteBayesianNetwork,
    HiddenMarkovModel,
)
from conin.representations import MAPQueryData, supported_representations
from conin.representations.pyomo import (
    PyomoBNRepresentation,
    PyomoDBNRepresentation,
    PyomoHMMRepresentation,
    PyomoMNRepresentation,
    PyomoStrictlyFeasibleBNRepresentation,
    PyomoStrictlyFeasibleDBNRepresentation,
    PyomoStrictlyFeasibleHMMRepresentation,
    PyomoStrictlyFeasibleMNRepresentation,
    PyomoVarWrapper,
)
from conin.util import State

# The factor-repn representations: they share the API tested below.
FACTOR_KINDS = ["pyomo", "pyomo_strictly_feasible"]

# ---------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------


@pytest.mark.parametrize("kind", FACTOR_KINDS)
@pytest.mark.parametrize(
    "model_type",
    [
        DiscreteMarkovNetwork,
        DiscreteBayesianNetwork,
        DynamicDiscreteBayesianNetwork,
        HiddenMarkovModel,
    ],
)
def test_pyomo_registered_families(model_type, kind):
    pairs = supported_representations(model_type)
    for family in (None, "pyomo", "smoek"):
        assert (kind, family) in pairs
    assert (kind, "toulbar2") not in pairs


def test_pyomo_network_flow_registered_families():
    pairs = supported_representations(HiddenMarkovModel)
    for family in (None, "pyomo", "smoek"):
        assert ("pyomo_network_flow", family) in pairs
    assert ("pyomo_network_flow", "toulbar2") not in pairs


@pytest.mark.parametrize("kind", FACTOR_KINDS)
def test_pyomo_rejects_toulbar2_constraints(kind):
    @toulbar2_constraint_fn()
    def noop(M, D):
        pass

    cmodel = ConstrainedGraphicalModel(mex.abc_mn(), noop)
    with pytest.raises(InvalidInputError, match=f"No '{kind}' representation"):
        cmodel.representation(kind)


@pytest.mark.parametrize(
    "cmodel, params, kind, cls",
    [
        (
            ConstrainedGraphicalModel(mex.abc_mn()),
            {},
            "pyomo",
            PyomoMNRepresentation,
        ),
        (
            ConstrainedGraphicalModel(bex.cancer_bn()),
            {},
            "pyomo",
            PyomoBNRepresentation,
        ),
        (
            ConstrainedGraphicalModel(dex.weather_dbn()),
            dict(stop=4),
            "pyomo",
            PyomoDBNRepresentation,
        ),
        (
            ConstrainedGraphicalModel(hex_.sticky_hmm()),
            dict(stop=4),
            "pyomo",
            PyomoHMMRepresentation,
        ),
        (
            ConstrainedGraphicalModel(mex.abc_mn()),
            {},
            "pyomo_strictly_feasible",
            PyomoStrictlyFeasibleMNRepresentation,
        ),
        (
            ConstrainedGraphicalModel(bex.cancer_bn()),
            {},
            "pyomo_strictly_feasible",
            PyomoStrictlyFeasibleBNRepresentation,
        ),
        (
            ConstrainedGraphicalModel(dex.weather_dbn()),
            dict(stop=4),
            "pyomo_strictly_feasible",
            PyomoStrictlyFeasibleDBNRepresentation,
        ),
        (
            ConstrainedGraphicalModel(hex_.sticky_hmm()),
            dict(stop=4),
            "pyomo_strictly_feasible",
            PyomoStrictlyFeasibleHMMRepresentation,
        ),
    ],
)
def test_pyomo_representation_classes(cmodel, params, kind, cls):
    repn = cmodel.representation(kind, **params)
    assert type(repn) is cls
    assert repn.kind == kind


@pytest.mark.parametrize(
    "cmodel, params",
    [
        (ConstrainedGraphicalModel(mex.abc_mn()), {}),
        (ConstrainedGraphicalModel(bex.cancer_bn()), {}),
        (ConstrainedGraphicalModel(dex.weather_dbn()), dict(stop=4)),
        (ConstrainedGraphicalModel(hex_.sticky_hmm()), dict(stop=4)),
    ],
)
def test_strictly_feasible_ip_has_every_factor_configuration(cmodel, params):
    # "pyomo" drops the factor rows without a weight (probability 0);
    # "pyomo_strictly_feasible" keeps every row of every factor.
    repn = cmodel.representation("pyomo", **params)
    assert set(repn.create_model().r) == set(repn.w)
    sf_repn = cmodel.representation("pyomo_strictly_feasible", **params)
    assert set(sf_repn.create_model().r) == {
        (f, x) for f in sf_repn.X for x in sf_repn.X[f]
    }


# ---------------------------------------------------------------------
# One representation serves several queries; structure params
# ---------------------------------------------------------------------


@pytest.mark.parametrize("kind", FACTOR_KINDS)
def test_mutating_a_returned_model_does_not_affect_the_next_one(kind):
    repn = mex.abc_all_different_mn(family="pyomo").representation(kind)
    M1 = repn.create_model()
    n_constraints = M1.nconstraints()
    M1.extra = pyo.Constraint(expr=M1.V("A", 0) == 1)
    M1.V("B", 1).fix(1)
    M1.del_component(M1.c1)

    M2 = repn.create_model()
    assert M2 is not M1
    assert M2.nconstraints() == n_constraints
    assert not hasattr(M2, "extra")
    assert not any(var.is_fixed() for var in M2.q.values())


@pytest.mark.parametrize("kind", FACTOR_KINDS)
def test_evidence_does_not_change_the_representation(kind):
    cmodel = ConstrainedGraphicalModel(mex.abc_mn())
    repn = cmodel.representation(kind)
    S_before = {k: list(v) for k, v in repn.S.items()}
    M1 = repn.create_model(MAPQueryData.of(repn.nodes, evidence={"B": 0}))
    assert M1.V("B", 0).is_fixed()
    M2 = repn.create_model()
    assert not any(var.is_fixed() for var in M2.q.values())
    assert repn.S == S_before


@pytest.mark.parametrize("kind", FACTOR_KINDS)
def test_omit_c5_is_a_create_model_option(kind):
    repn = ConstrainedGraphicalModel(mex.abc_mn()).representation(kind)
    assert hasattr(repn.create_model(), "c5")
    assert not hasattr(repn.create_model(omit_c5=True), "c5")


@pytest.mark.parametrize("kind", FACTOR_KINDS)
def test_dbn_structure_params_start_and_stop(kind):
    cmodel = ConstrainedGraphicalModel(dex.weather_dbn())
    r4 = cmodel.representation(kind, stop=4)
    r5 = cmodel.representation(kind, stop=5)
    assert (r4.start, r4.stop, r5.stop) == (0, 4, 5)
    assert len(r5.nodes) > len(r4.nodes)


@pytest.mark.parametrize("kind", FACTOR_KINDS)
def test_hmm_structure_params_start_and_stop(kind):
    cmodel = ConstrainedGraphicalModel(hex_.sticky_hmm())
    r4 = cmodel.representation(kind, stop=4)
    r5 = cmodel.representation(kind, stop=5)
    assert (r4.start, r4.stop, r5.stop) == (0, 4, 5)
    assert len(r5.nodes) > len(r4.nodes)


def _fixed_variables(model):
    return {v.name for v in model.component_data_objects(pyo.Var) if v.fixed}


@pytest.mark.parametrize("kind", FACTOR_KINDS)
def test_hmm_create_model_fixes_the_observations(kind):
    # The observations are the evidence on the unrolled E nodes.
    observed = ["o0", "o0", "o1", "o0", "o0"]
    repn = hex_.sticky_hmm().representation(kind, stop=4)
    evidence = {("E", t): o for t, o in enumerate(observed)}
    model = repn.create_model(MAPQueryData.of(repn.nodes, evidence=evidence))
    assert all(model.V(node, State(o)).is_fixed() for node, o in evidence.items())
    assert not any(model.V("H", t, "h0").is_fixed() for t in range(5))


def test_network_flow_structure_params_variable_domains():
    cmodel = ConstrainedGraphicalModel(hex_.sticky_hmm())
    default = cmodel.representation("pyomo_network_flow")
    assert (default.x_binary, default.y_binary) == (True, False)
    relaxed = cmodel.representation("pyomo_network_flow", x_binary=False)
    M, _ = relaxed.create_model(observed=["o0", "o1"])
    assert not M.hmm.x[0, 0].is_binary()
    M, _ = default.create_model(observed=["o0", "o1"])
    assert M.hmm.x[0, 0].is_binary()


# ---------------------------------------------------------------------
# Constraint data seen by user functions
# ---------------------------------------------------------------------


def _recording_constraint(seen):
    @pyomo_constraint_fn()
    def record(M, D):
        seen.append(D)

    return record


@pytest.mark.parametrize("kind", FACTOR_KINDS)
def test_constraint_data_mn(kind):
    seen = []
    cmodel = ConstrainedGraphicalModel(mex.abc_mn(), _recording_constraint(seen))
    repn = cmodel.representation(kind)
    repn.create_model(MAPQueryData.of(repn.nodes, evidence={"B": 0}))
    assert seen == [munch.Munch(variables=["A", "C"], evidence={"B": 0})]


@pytest.mark.parametrize("kind", FACTOR_KINDS)
def test_constraint_data_dbn(kind):
    seen = []
    cmodel = ConstrainedGraphicalModel(dex.weather_dbn(), _recording_constraint(seen))
    repn = cmodel.representation(kind, start=0, stop=2)
    repn.create_model()
    # By default, every node is a query variable.
    assert seen == [
        munch.Munch(
            start=0, stop=2, variables=list(repn.nodes), evidence={}, T=[0, 1, 2]
        )
    ]


@pytest.mark.parametrize("kind", FACTOR_KINDS)
def test_constraint_data_hmm(kind):
    seen = []
    hmm = hex_.sticky_hmm()
    cmodel = ConstrainedGraphicalModel(hmm, _recording_constraint(seen))
    evidence = {("E", 0): "o0", ("E", 1): "o1"}
    repn = cmodel.representation(kind, stop=1)
    repn.create_model(MAPQueryData.of(repn.nodes, evidence=evidence))
    assert seen == [
        munch.Munch(
            start=0,
            stop=1,
            variables=[("H", 0), ("H", 1)],
            evidence=evidence,
            T=[0, 1],
            hmm=munch.Munch(
                hidden_to_internal=hmm.representation("matvec").hidden_to_internal,
            ),
        )
    ]


# ---------------------------------------------------------------------
# Regression: the HMM network_flow branch could return None
# ---------------------------------------------------------------------


# ---------------------------------------------------------------------
# Regression: V lookups returned (rather than raised) KeyError
# ---------------------------------------------------------------------


def test_network_flow_V_lookups():
    repn = ConstrainedGraphicalModel(hex_.sticky_hmm()).representation(
        "pyomo_network_flow"
    )
    M, _ = repn.create_model(observed=["o0", "o1"])
    assert isinstance(M.V, PyomoVarWrapper)
    assert M.V("H", 1, "h0") is M.hmm.x[1, 0]
    assert M.V(("H", 1), "h1") is M.hmm.x[1, 1]
    assert M.V[("H", 0), State("h1")] is M.hmm.x[0, 1]


def test_var_wrapper_is_one_class():
    # PyomoVarWrapper lives in conin.util.var_wrapper (so conin.constraints.smoek
    # can use it without an import cycle) and is re-exported here.
    import conin.representations.pyomo.factor_repn.common as pyomo_common
    import conin.representations.pyomo.strictly_feasible_factor_repn.common as sf_common
    from conin.util.var_wrapper import PyomoVarWrapper as util_wrapper

    assert PyomoVarWrapper is util_wrapper is pyomo_common.PyomoVarWrapper
    assert PyomoVarWrapper is sf_common.PyomoVarWrapper


def test_network_flow_V_bad_arity_raises():
    repn = ConstrainedGraphicalModel(hex_.sticky_hmm()).representation(
        "pyomo_network_flow"
    )
    M, _ = repn.create_model(observed=["o0", "o1"])
    with pytest.raises(TypeError, match="2 or 3 arguments"):
        M.V("H")
    with pytest.raises(TypeError, match="2 or 3 arguments"):
        M.V("H", 0, "h0", "extra")


def test_network_flow_V_missing_key_raises():
    repn = ConstrainedGraphicalModel(hex_.sticky_hmm()).representation(
        "pyomo_network_flow"
    )
    M, _ = repn.create_model(observed=["o0", "o1"])
    with pytest.raises(KeyError):
        M.V("H", 5, "h0")
    with pytest.raises(KeyError):
        M.V("H", 0, "no-such-state")


# ---------------------------------------------------------------------
# Network flow with smoek constraints (newly registered)
# ---------------------------------------------------------------------


# ---------------------------------------------------------------------
# map_query(method="integer_program") on an HMM: the ip_formulation branches
# ---------------------------------------------------------------------


# ---------------------------------------------------------------------
# Regression: a pyomo constraint that reused a component name replaced the
# earlier component with only a Pyomo warning, so the MAP was wrong
# ---------------------------------------------------------------------


def _count_constraint(name, state):
    def count(model, data):
        expr = sum(model.V("H", t, state) for t in data.T) >= 1
        setattr(model, name, pyo.Constraint(expr=expr))

    return pyomo_constraint_fn(name=f"at_least_one_{state}")(count)


def _create_pyomo_model(cmodel, kind):
    if kind in FACTOR_KINDS:
        repn = cmodel.representation(kind, stop=2)
        evidence = {("E", t): "o0" for t in range(3)}
        return repn.create_model(MAPQueryData.of(repn.nodes, evidence=evidence))
    return cmodel.representation(kind).create_model(observed=["o0"] * 3)


@pytest.mark.parametrize("kind", FACTOR_KINDS + ["pyomo_network_flow"])
def test_pyomo_constraints_cannot_reuse_a_name(kind):
    cmodel = ConstrainedGraphicalModel(
        hex_.sticky_hmm(),
        constraints=[_count_constraint("cnt", "h0"), _count_constraint("cnt", "h1")],
    )
    with pytest.raises(InvalidInputError, match=r"'at_least_one_h1' replaced .*'cnt'"):
        _create_pyomo_model(cmodel, kind)


@pytest.mark.parametrize(
    "kind, name",
    [
        ("pyomo", "q"),
        ("pyomo", "o"),
        ("pyomo_strictly_feasible", "q"),
        ("pyomo_strictly_feasible", "o"),
        ("pyomo_network_flow", "hmm"),
    ],
)
def test_pyomo_constraints_cannot_replace_conin_components(kind, name):
    cmodel = ConstrainedGraphicalModel(
        hex_.sticky_hmm(), constraints=[_count_constraint(name, "h1")]
    )
    with pytest.raises(
        InvalidInputError, match=rf"replaced the components \['{name}'\]"
    ):
        _create_pyomo_model(cmodel, kind)


@pytest.mark.parametrize("kind", FACTOR_KINDS)
def test_pyomo_constraint_cannot_take_the_smoek_block_name(kind):
    pytest.importorskip("smoek")
    from conin.constraints import smoek_constraint_fn

    @smoek_constraint_fn
    def some_h0(model, data):
        return sum(model.V("H", t, "h0") for t in data.T) >= 1

    # The pyomo constraint comes first, so it is applied before the smoek block
    # is added.
    cmodel = ConstrainedGraphicalModel(
        hex_.sticky_hmm(),
        constraints=[_count_constraint("smoek_constraints", "h1"), some_h0],
    )
    with pytest.raises(
        InvalidInputError, match="already has a component smoek_constraints"
    ):
        _create_pyomo_model(cmodel, kind)

"""Tests for the "variable_elimination" representations and variable elimination."""

import munch
import pytest

import conin.examples.bayesian_network as bex
import conin.examples.dynamic_bayesian_network as dex
import conin.examples.hidden_markov_model as hex_
import conin.examples.markov_network as mex
from conin.constrained_models import ConstrainedGraphicalModel
from conin.constraints import (
    FactorOracleConstraint,
    oracle_constraint_fn,
    pyomo_constraint_fn,
)
from conin.exceptions import InvalidInputError
from conin.graphical_models import (
    DiscreteBayesianNetwork,
    DiscreteMarkovNetwork,
    DynamicDiscreteBayesianNetwork,
    HiddenMarkovModel,
    create_bn_from_dbn,
    create_dbn_from_hmm,
)
from conin.representations import supported_representations
from conin.representations.variable_elimination import (
    VariableEliminationBNRepresentation,
    VariableEliminationDBNRepresentation,
    VariableEliminationHMMRepresentation,
    VariableEliminationMNRepresentation,
)


def _abc_all_different():
    @oracle_constraint_fn(nodes=["A", "B", "C"])
    def all_different(states):
        return len(set(states.values())) == 3

    return all_different


# ---------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------


@pytest.mark.parametrize(
    "model_type",
    [
        DiscreteMarkovNetwork,
        DiscreteBayesianNetwork,
        DynamicDiscreteBayesianNetwork,
        HiddenMarkovModel,
    ],
)
def test_factor_registered_families(model_type):
    pairs = supported_representations(model_type)
    for family in (None, "factor_oracle", "smoek"):
        assert ("variable_elimination", family) in pairs
    for family in ("pyomo", "toulbar2", "oracle", "mvr"):
        assert ("variable_elimination", family) not in pairs


def test_factor_rejects_pyomo_constraints():
    @pyomo_constraint_fn()
    def noop(M, D):
        pass

    cmodel = ConstrainedGraphicalModel(mex.ABC().pgm, noop)
    with pytest.raises(
        InvalidInputError, match="No 'variable_elimination' representation"
    ):
        cmodel.representation("variable_elimination")


@pytest.mark.parametrize(
    "cmodel,params,cls",
    [
        (
            ConstrainedGraphicalModel(mex.ABC().pgm),
            {},
            VariableEliminationMNRepresentation,
        ),
        (
            ConstrainedGraphicalModel(bex.cancer1_BN().pgm),
            {},
            VariableEliminationBNRepresentation,
        ),
        (
            ConstrainedGraphicalModel(dex.weather().pgm),
            dict(stop=4),
            VariableEliminationDBNRepresentation,
        ),
        (
            ConstrainedGraphicalModel(hex_.create_hmm1()),
            dict(stop=4),
            VariableEliminationHMMRepresentation,
        ),
    ],
)
def test_factor_representation_classes(cmodel, params, cls):
    repn = cmodel.representation("variable_elimination", **params)
    assert type(repn) is cls
    assert repn.kind == "variable_elimination"
    # Unconstrained: the VE model has the factors (or CPDs) of the model.
    assert isinstance(repn.ve_model, DiscreteMarkovNetwork)
    assert set(repn.ve_model.nodes) == set(repn.nodes)
    expected = repn.pgm.factors if hasattr(repn.pgm, "factors") else repn.pgm.cpds
    assert len(repn.ve_model.factors) == len(expected)
    if isinstance(repn.pgm, DiscreteMarkovNetwork):
        assert repn.ve_model is repn.pgm
    assert repn.indicator_factors == ()


def test_indicator_factors_are_the_constraint_factors():
    cmodel = ConstrainedGraphicalModel(mex.ABC().pgm, _abc_all_different())
    repn = cmodel.representation("variable_elimination")
    (indicator,) = repn.indicator_factors
    assert set(indicator.nodes) == {"A", "B", "C"}
    assert repn.ve_model.factors[-1] is indicator


# ---------------------------------------------------------------------
# Structure params
# ---------------------------------------------------------------------


def test_dbn_structure_params():
    dbn = dex.weather().pgm
    cmodel = ConstrainedGraphicalModel(dbn)
    default = cmodel.representation("variable_elimination")
    assert (default.start, default.stop) == (0, 1)
    # (start > 0 fails in create_bn_from_dbn for every backend.)
    repn = cmodel.representation("variable_elimination", start=0, stop=3)
    assert (repn.start, repn.stop) == (0, 3)
    assert repn.constraint_data() == munch.Munch(start=0, stop=3, T=[0, 1, 2, 3])
    assert set(repn.nodes) == set(create_bn_from_dbn(dbn=dbn, start=0, stop=3).nodes)


def test_hmm_structure_params():
    hmm = hex_.create_hmm1()
    cmodel = ConstrainedGraphicalModel(hmm)
    with pytest.raises(InvalidInputError, match="needs a stop time"):
        cmodel.representation("variable_elimination")
    repn = cmodel.representation("variable_elimination", stop=3)
    assert (repn.start, repn.stop) == (0, 3)
    assert repn.constraint_data() == munch.Munch(
        start=0,
        stop=3,
        T=[0, 1, 2, 3],
        hmm=munch.Munch(
            hidden_to_internal=hmm.representation("matvec").hidden_to_internal,
        ),
    )
    unrolled = create_bn_from_dbn(dbn=create_dbn_from_hmm(hmm), start=0, stop=3)
    assert set(repn.nodes) == set(unrolled.nodes)


# ---------------------------------------------------------------------
# The constraint data each model passes
# ---------------------------------------------------------------------


def _recording_constraint(seen, nodes):
    def scope(data):
        seen.append(data)
        return nodes

    return FactorOracleConstraint(func=lambda s: True, nodes=scope, name="rec")


def test_constraint_data_mn_bn_is_none():
    seen = []
    ConstrainedGraphicalModel(
        mex.ABC().pgm, _recording_constraint(seen, ["A"])
    ).representation("variable_elimination")
    ConstrainedGraphicalModel(
        bex.cancer1_BN().pgm, _recording_constraint(seen, ["Smoker"])
    ).representation("variable_elimination")
    assert seen == [None, None]


def test_constraint_data_dbn_and_hmm():
    seen = []
    ConstrainedGraphicalModel(
        dex.simple1_DDBN().pgm, _recording_constraint(seen, [("A", 0)])
    ).representation("variable_elimination", stop=2)
    hmm = hex_.create_hmm1()
    ConstrainedGraphicalModel(
        hmm, _recording_constraint(seen, [("H", 0)])
    ).representation("variable_elimination", stop=2)
    assert seen == [
        munch.Munch(start=0, stop=2, T=[0, 1, 2]),
        munch.Munch(
            start=0,
            stop=2,
            T=[0, 1, 2],
            hmm=munch.Munch(
                hidden_to_internal=hmm.representation("matvec").hidden_to_internal,
            ),
        ),
    ]


# ---------------------------------------------------------------------
# Queries don't mutate the representation
# ---------------------------------------------------------------------


# ---------------------------------------------------------------------
# Regression tests
# ---------------------------------------------------------------------


def test_constraints_are_materialised_at_build_time():
    seen = []
    cmodel = ConstrainedGraphicalModel(
        bex.cancer1_BN().pgm, _recording_constraint(seen, ["Smoker"])
    )
    repn = cmodel.representation("variable_elimination")
    assert len(seen) == 1
    # One indicator factor over the scope, no new node
    assert repn.ve_model.factors[-1].nodes == ["Smoker"]
    assert set(repn.ve_model.nodes) == set(repn.nodes)

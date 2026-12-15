"""Tests for the "toulbar2" representations."""

import munch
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
    create_bn_from_dbn,
)
from conin.io import save_model
from conin.representations import supported_representations
from conin.representations.toulbar2 import (
    Toulbar2BNRepresentation,
    Toulbar2DBNRepresentation,
    Toulbar2HMMRepresentation,
    Toulbar2MNRepresentation,
)
from conin.util import try_import

with try_import() as pytoulbar2_available:
    pass

skipif_toulbar2_not_available = pytest.mark.skipif(
    not pytoulbar2_available, reason="pytoulbar2 not installed"
)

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
def test_toulbar2_registered_families(model_type):
    pairs = supported_representations(model_type)
    for family in (None, "toulbar2", "smoek"):
        assert ("toulbar2", family) in pairs
    assert ("toulbar2", "pyomo") not in pairs


def test_toulbar2_rejects_pyomo_constraints():
    @pyomo_constraint_fn()
    def noop(M, D):
        pass

    cmodel = ConstrainedGraphicalModel(mex.ABC().pgm, noop)
    with pytest.raises(InvalidInputError, match="No 'toulbar2' representation"):
        cmodel.representation("toulbar2")


@pytest.mark.parametrize(
    "cmodel,params,cls",
    [
        (
            ConstrainedGraphicalModel(mex.ABC().pgm),
            {},
            Toulbar2MNRepresentation,
        ),
        (
            ConstrainedGraphicalModel(bex.cancer1_BN().pgm),
            {},
            Toulbar2BNRepresentation,
        ),
        (
            ConstrainedGraphicalModel(dex.weather().pgm),
            dict(stop=4),
            Toulbar2DBNRepresentation,
        ),
        (
            ConstrainedGraphicalModel(hex_.create_hmm1()),
            dict(stop=4),
            Toulbar2HMMRepresentation,
        ),
    ],
)
def test_toulbar2_representation_classes(cmodel, params, cls):
    repn = cmodel.representation("toulbar2", **params)
    assert type(repn) is cls
    assert repn.kind == "toulbar2"


# ---------------------------------------------------------------------
# The UAI text is what save_model writes
# ---------------------------------------------------------------------


def test_uai_text_matches_save_model(tmp_path):
    dbn = dex.weather().pgm
    cases = [
        (ConstrainedGraphicalModel(mex.ABC().pgm), {}, None),
        (ConstrainedGraphicalModel(bex.cancer1_BN().pgm), {}, None),
        (
            ConstrainedGraphicalModel(dbn),
            dict(start=0, stop=3),
            create_bn_from_dbn(dbn=dbn, start=0, stop=3),
        ),
    ]
    for cmodel, params, unrolled in cases:
        repn = cmodel.representation("toulbar2", **params)
        filename = str(tmp_path / "model.uai")
        save_model(cmodel.model if unrolled is None else unrolled, filename)
        with open(filename) as f:
            assert repn.uai_text == f.read()


def test_var_wrapper_follows_the_state_order():
    pgm = bex.cancer1_BN().pgm
    repn = ConstrainedGraphicalModel(pgm).representation("toulbar2")
    from conin.representations.toulbar2 import Toulbar2VarWrapper

    V = Toulbar2VarWrapper(repn.uai_model)
    for i, node in enumerate(pgm.nodes):
        assert V[node] == i
        for j, state in enumerate(pgm.states_of(node)):
            assert V(node, state, coef=3) == (i, j, 3)


# ---------------------------------------------------------------------
# One representation serves several queries; structure params
# ---------------------------------------------------------------------


@skipif_toulbar2_not_available
def test_evidence_does_not_change_the_representation():
    repn = ConstrainedGraphicalModel(mex.ABC().pgm).representation("toulbar2")
    text = repn.uai_text
    M1 = repn.create_model(evidence={"B": 0})
    assert M1.V_evidence == {"B"}
    M2 = repn.create_model()
    assert M2.V_evidence == set()
    assert repn.uai_text == text


def test_dbn_structure_params_start_and_stop():
    cmodel = ConstrainedGraphicalModel(dex.weather().pgm)
    r4 = cmodel.representation("toulbar2", stop=4)
    r5 = cmodel.representation("toulbar2", stop=5)
    assert (r4.start, r4.stop, r5.stop) == (0, 4, 5)
    assert len(r5.nodes) > len(r4.nodes)


def test_hmm_structure_params_start_and_stop():
    cmodel = ConstrainedGraphicalModel(hex_.create_hmm1())
    r4 = cmodel.representation("toulbar2", stop=4)
    r5 = cmodel.representation("toulbar2", stop=5)
    assert (r4.start, r4.stop, r5.stop) == (0, 4, 5)
    assert len(r5.nodes) > len(r4.nodes)


@skipif_toulbar2_not_available
def test_write_uai_file_writes_the_uai_text(tmp_path):
    repn = ConstrainedGraphicalModel(mex.ABC().pgm).representation("toulbar2")
    filename = str(tmp_path / "out.uai")
    repn.create_model(verbose=-1, write_uai_file=filename)
    with open(filename) as f:
        assert f.read() == repn.uai_text


# ---------------------------------------------------------------------
# Constraint data seen by user functions
# ---------------------------------------------------------------------


def _recording_constraint(seen):
    @toulbar2_constraint_fn()
    def record(M, D):
        seen.append(D)

    return record


@skipif_toulbar2_not_available
def test_constraint_data_mn():
    seen = []
    cmodel = ConstrainedGraphicalModel(mex.ABC().pgm, _recording_constraint(seen))
    cmodel.representation("toulbar2").create_model(evidence={"B": 0})
    assert seen == [munch.Munch(variables=None, evidence={"B": 0})]


@skipif_toulbar2_not_available
def test_constraint_data_dbn():
    seen = []
    cmodel = ConstrainedGraphicalModel(dex.weather().pgm, _recording_constraint(seen))
    cmodel.representation("toulbar2", start=0, stop=2).create_model()
    assert seen == [
        munch.Munch(start=0, stop=2, variables=None, evidence=None, T=[0, 1, 2])
    ]


@skipif_toulbar2_not_available
def test_constraint_data_hmm():
    seen = []
    hmm = hex_.create_hmm1()
    cmodel = ConstrainedGraphicalModel(hmm, _recording_constraint(seen))
    evidence = {("E", 0): "o0", ("E", 1): "o1"}
    cmodel.representation("toulbar2", stop=1).create_model(evidence=evidence)
    assert seen == [
        munch.Munch(
            start=0,
            stop=1,
            variables=None,
            evidence=evidence,
            T=[0, 1],
            hmm=munch.Munch(
                hidden_to_internal=hmm.representation("matvec").hidden_to_internal,
            ),
        )
    ]


# ---------------------------------------------------------------------
# Regression: solve_toulbar2_map_query_model rejected extra **options (e.g. verbose)
# ---------------------------------------------------------------------


# ---------------------------------------------------------------------
# Regression: the DBN/HMM toulbar2 paths didn't check that pytoulbar2 is available
# ---------------------------------------------------------------------


def _dump(model, path):
    """The CFN text of a toulbar2 model."""
    model.Dump(str(path))
    return path.read_text()


@skipif_toulbar2_not_available
def test_two_create_models_give_independent_cfns(tmp_path):
    repn = ConstrainedGraphicalModel(mex.ABC().pgm).representation("toulbar2")
    fresh = _dump(repn.create_model(), tmp_path / "fresh.cfn")

    M1 = repn.create_model()
    M1.Assign(M1.V["A"], 0)
    M1.AddGeneralizedLinearConstraint([M1.V("B", 0)], ">=", 1)

    # Changing M1 leaves a later model as built
    M2 = repn.create_model()
    assert M2 is not M1
    assert M2.V is not M1.V
    assert M2.V_evidence == set()
    assert M2.GetNbConstrs() == 0
    assert _dump(M2, tmp_path / "m2.cfn") == fresh


@skipif_toulbar2_not_available
def test_hmm_create_model_takes_the_observations(tmp_path):
    # A list of observations is the evidence on the unrolled E nodes
    observed = ["o0", "o0", "o1", "o0", "o0"]
    repn = hex_.create_hmm1().representation("toulbar2", stop=4)
    dbn_evidence = {("E", t): o for t, o in enumerate(observed)}
    expected = _dump(repn.create_model(evidence=dbn_evidence), tmp_path / "dbn.cfn")
    M = repn.create_model(evidence=observed)
    assert M.V_evidence == set(dbn_evidence)
    assert _dump(M, tmp_path / "list.cfn") == expected
    with pytest.raises(InvalidInputError, match="unrolled until stop=4"):
        repn.create_model(evidence=observed[:4])

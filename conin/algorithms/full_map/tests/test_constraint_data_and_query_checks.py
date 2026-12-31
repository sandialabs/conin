"""Regression tests: the constrained model's ``data`` reaches every backend's
constraint functions, and the integer-program and toulbar2 queries share the
same query checks."""

import munch
import pytest
import pyomo.environ as pyo

import conin.examples.bayesian_network as bex
import conin.examples.dynamic_bayesian_network as dex
import conin.examples.hidden_markov_model as hex_
import conin.examples.markov_network as mex
from conin.algorithms.feasibility import is_feasible
from conin.config import default_mip_solver
from conin.constrained_models import ConstrainedGraphicalModel
from conin.exceptions import InvalidInputError
from conin.constraints import (
    FactorOracleConstraint,
    OracleConstraint,
    pyomo_constraint_fn,
    toulbar2_constraint_fn,
)
from conin.algorithms.full_map import fmap_query
from conin.util.progress import messages
from conin.util import try_import
from conin.tests.optional import needs_mip

with try_import() as pytoulbar2_available:
    import pytoulbar2  # noqa: F401

skipif_toulbar2_not_available = pytest.mark.skipif(
    not pytoulbar2_available, reason="pytoulbar2 not installed"
)

_CLASSES = {
    "mn": (ConstrainedGraphicalModel, lambda: mex.abc_mn(), {}),
    "bn": (ConstrainedGraphicalModel, lambda: bex.cancer_bn(), {}),
    "dbn": (
        ConstrainedGraphicalModel,
        lambda: dex.weather_dbn(),
        dict(start=0, stop=2),
    ),
    "hmm": (ConstrainedGraphicalModel, hex_.sticky_hmm, dict(stop=1)),
}

# The fields each representation adds (what the functions saw before, when
# the application data was dropped).
_FIELDS = {
    ("pyomo", "mn"): dict(variables=None, evidence=None),
    ("pyomo", "dbn"): dict(start=0, stop=2, variables=None, evidence=None, T=[0, 1, 2]),
    ("pyomo", "hmm"): dict(start=0, stop=1, variables=None, evidence=None),
    ("toulbar2", "bn"): dict(variables=None, evidence=None),
    ("toulbar2", "hmm"): dict(start=0, stop=1, variables=None, evidence=None),
}


def _recorder(kind, seen):
    decorator = pyomo_constraint_fn if kind == "pyomo" else toulbar2_constraint_fn

    @decorator()
    def record(M, D):
        seen.append(D)

    return record


# ---------------------------------------------------------------------
# Regression: the "pyomo", "toulbar2" and "variable_elimination" representations (and
# is_feasible and the oracle representation) never passed the constrained
# model's data to constraint functions; only network flow did
# ---------------------------------------------------------------------


@pytest.mark.parametrize(
    "kind,model",
    [
        ("pyomo", "mn"),
        ("pyomo", "dbn"),
        ("pyomo", "hmm"),
        pytest.param("toulbar2", "bn", marks=skipif_toulbar2_not_available),
        pytest.param("toulbar2", "hmm", marks=skipif_toulbar2_not_available),
    ],
)
def test_application_data_reaches_the_constraint_functions(kind, model):
    cls, make, params = _CLASSES[model]
    seen = []
    app = munch.Munch(k=3)
    cmodel = cls(make(), _recorder(kind, seen), data=app)
    cmodel.representation(kind, **params).create_model()
    (data,) = seen
    assert data.k == 3
    for key, value in _FIELDS[kind, model].items():
        assert data[key] == value
    # The representation sets its fields on a copy: the user's object is
    # unchanged.
    assert app == munch.Munch(k=3)


@pytest.mark.parametrize("kind", ["pyomo", "toulbar2"])
def test_without_application_data_the_fields_are_unchanged(kind):
    if kind == "toulbar2" and not pytoulbar2_available:
        pytest.skip("pytoulbar2 not installed")
    seen = []
    cmodel = ConstrainedGraphicalModel(mex.abc_mn(), _recorder(kind, seen))
    cmodel.representation(kind).create_model(evidence={"B": 0})
    assert seen == [munch.Munch(variables=None, evidence={"B": 0})]


def test_a_representation_field_replaces_an_application_field():
    seen = []
    cmodel = ConstrainedGraphicalModel(
        dex.weather_dbn(),
        _recorder("pyomo", seen),
        data=munch.Munch(T="user", other=1),
    )
    cmodel.representation("pyomo", start=0, stop=1).create_model()
    assert seen[0].T == [0, 1] and seen[0].other == 1


def test_attribute_style_application_data():
    class AppData:
        k = 3

    seen = []
    cmodel = ConstrainedGraphicalModel(
        hex_.sticky_hmm(), _recorder("pyomo", seen), data=AppData()
    )
    cmodel.representation("pyomo", stop=1).create_model()
    assert seen[0].k == 3 and seen[0].T == [0, 1]
    assert not hasattr(cmodel.data, "hmm")


def _count_h0_at_most(data_key):
    """A 2-argument predicate: at most ``data[data_key]`` "h0" states."""
    return (
        lambda states, data: sum(v == "h0" for v in states.values()) <= data[data_key]
    )


def test_factor_representation_passes_the_application_data():
    seen = []

    def nodes(data):
        seen.append(data)
        return [("H", t) for t in data.T]

    constraint = FactorOracleConstraint(
        func=lambda states, data: sum(v == "h0" for v in states.values()) <= data.k,
        nodes=nodes,
        name="at_most_k",
    )
    cmodel = ConstrainedGraphicalModel(
        hex_.sticky_hmm(), constraint, data=munch.Munch(k=1)
    )
    cmodel.representation("variable_elimination", start=0, stop=2)
    assert seen and all(d.k == 1 and d.T == [0, 1, 2] for d in seen)
    assert cmodel.data == munch.Munch(k=1)


def test_variable_elimination_uses_the_application_data():
    constraint = FactorOracleConstraint(
        func=lambda states, data: sum(v == "h0" for v in states.values()) <= data.k,
        nodes=lambda data: [("H", t) for t in data.T],
        name="at_most_k",
    )
    cmodel = ConstrainedGraphicalModel(
        hex_.sticky_hmm(), constraint, data=munch.Munch(k=1)
    )
    results = fmap_query(cmodel, method="variable_elimination", evidence=["o0"] * 4)
    assert results.solution.states.count("h0") <= 1


def test_oracle_predicates_see_the_application_data():
    constraint = OracleConstraint(func=_count_h0_at_most("k"))
    cmodel = ConstrainedGraphicalModel(
        hex_.sticky_hmm(), constraint, data=munch.Munch(k=2)
    )
    observed = ["o0"] * 6
    results = fmap_query(cmodel, method="a_star", evidence=observed)
    assert results.solution.states.count("h0") <= 2
    # The unconstrained optimum has more "h0" states.
    assert (
        fmap_query(
            cmodel.model, method="a_star", evidence=observed
        ).solution.states.count("h0")
        > 2
    )
    assert is_feasible(cmodel, results.solution.states)
    assert not is_feasible(cmodel, ["h0"] * 6)
    assert cmodel.data == munch.Munch(k=2)


def test_is_feasible_passes_the_application_data():
    def at_most_k(states, data):
        return sum(v for v in states.values()) <= data.k

    mn = mex.abc_mn()
    constraint = FactorOracleConstraint(func=at_most_k, nodes=["A", "B"], name="c")
    cmodel = ConstrainedGraphicalModel(mn, constraint, data=munch.Munch(k=1))
    assert is_feasible(cmodel, {"A": 1, "B": 0, "C": 2})
    assert not is_feasible(cmodel, {"A": 1, "B": 1, "C": 0})


def test_is_feasible_dbn_sets_T_on_a_copy_of_the_application_data():
    seen = []

    def func(states, data):
        seen.append(data)
        return True

    dbn = dex.simple1_dbn()
    constraint = FactorOracleConstraint(func=func, nodes=[("A", 0)], name="c")
    cmodel = ConstrainedGraphicalModel(dbn, constraint, data=munch.Munch(k=1))
    is_feasible(cmodel, {("A", 0): 0, ("A", 1): 0, ("B", 0): 0, ("B", 1): 0})
    assert seen == [munch.Munch(k=1, start=0, stop=1, T=[0, 1])]
    assert cmodel.data == munch.Munch(k=1)


@needs_mip
def test_integer_program_solves_with_the_application_data():
    @pyomo_constraint_fn()
    def at_most_k_zeros(M, D):
        M.c = pyo.Constraint(expr=sum(M.V(("H", t), "h0") for t in D.T) <= D.k)

    cmodel = ConstrainedGraphicalModel(
        hex_.sticky_hmm(), at_most_k_zeros, data=munch.Munch(k=2)
    )
    results = fmap_query(
        cmodel,
        method="integer_program",
        evidence=["o0"] * 6,
        solver=default_mip_solver,
    )
    assert results.solution.states.count("h0") <= 2


# ---------------------------------------------------------------------
# Regression: the toulbar2 queries ignored `variables` (they returned every
# variable), while the integer-program queries raise RuntimeError
# ---------------------------------------------------------------------


@skipif_toulbar2_not_available
@pytest.mark.parametrize(
    "make,kwds,variables",
    [
        (lambda: mex.abc_mn(), {}, ["A"]),
        (lambda: bex.cancer_bn(), {}, ["Cancer"]),
        (lambda: dex.simple1_dbn(), dict(stop=1), [("A", 0)]),
        (hex_.sticky_hmm, dict(evidence=["o0", "o1"]), [("H", 0)]),
    ],
    ids=["mn", "bn", "dbn", "hmm"],
)
def test_toulbar2_partial_variables_raise_not_implemented_error(make, kwds, variables):
    with pytest.raises(NotImplementedError):
        fmap_query(make(), method="toulbar2", variables=variables, **kwds)


@skipif_toulbar2_not_available
@needs_mip
@pytest.mark.parametrize(
    "make,kwds,variables",
    [
        (lambda: mex.abc_mn(), {}, ["A"]),
        (lambda: bex.cancer_bn(), {}, ["Cancer"]),
        (lambda: dex.simple1_dbn(), dict(stop=1), [("A", 0)]),
        (hex_.sticky_hmm, dict(evidence=["o0", "o1"]), [("H", 0)]),
    ],
    ids=["mn", "bn", "dbn", "hmm"],
)
def test_partial_variables_raise_the_same_error_on_both_backends(make, kwds, variables):
    messages = []
    for method, solver in [
        ("toulbar2", {}),
        ("integer_program", dict(solver=default_mip_solver)),
    ]:
        with pytest.raises(NotImplementedError) as exc:
            fmap_query(make(), method=method, variables=variables, **solver, **kwds)
        messages.append(str(exc.value))
    assert messages[0] == messages[1]


@skipif_toulbar2_not_available
def test_toulbar2_all_variables_is_a_full_query():
    bn = bex.cancer_bn()
    full = fmap_query(bn, method="toulbar2")
    named = fmap_query(bn, method="toulbar2", variables=list(bn.nodes))
    assert named.solution.states == full.solution.states


# ---------------------------------------------------------------------
# Regression: one solver per backend, so the options mean the same for every
# model type
# ---------------------------------------------------------------------


@pytest.mark.parametrize(
    "method,kwds",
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
def test_hmm_solution_with_evidence_raises(method, kwds):
    # The solutions of an HMM hold only the hidden states, so the option
    # would have no effect.
    with pytest.raises(
        InvalidInputError,
        match=rf"^Option 'solution_with_evidence' of fmap_query\(method='{method}'\) "
        "applies only when model is not 'hmm'",
    ):
        fmap_query(
            hex_.sticky_hmm(),
            method=method,
            evidence=["o0", "o1"],
            solution_with_evidence=True,
            **kwds,
        )


@needs_mip
@pytest.mark.parametrize(
    "make,kwds",
    [
        (lambda: dex.simple1_dbn(), {}),
        (hex_.sticky_hmm, dict(evidence=["o0", "o1"])),
    ],
    ids=["dbn", "hmm"],
)
def test_integer_program_progress_on_dbns_and_hmms(capsys, make, kwds):
    # timing=True (now progress=True) was ignored by the DBN and HMM integer
    # programs.
    fmap_query(
        make(),
        method="integer_program",
        progress=True,
        solver=default_mip_solver,
        **kwds,
    )
    lines = messages(capsys.readouterr().out)
    assert lines[1] == "Building the integer program (markov_network)"
    assert lines[-1] == "Done: optimal, 1 solution"


def test_fmap_query_has_no_timing_keyword():
    # timing= became the progress option of the methods that print.
    with pytest.raises(TypeError, match="Unexpected options .*: timing"):
        fmap_query(hex_.sticky_hmm(), method="viterbi", evidence=["o0"], timing=True)


@needs_mip
def test_strictly_feasible_progress(capsys):
    fmap_query(
        mex.abc_mn(),
        method="integer_program",
        ip_formulation="strictly_feasible",
        progress=True,
        solver=default_mip_solver,
    )
    lines = messages(capsys.readouterr().out)
    assert lines[1] == "Building the integer program (strictly_feasible)"
    assert lines[3:] == [
        f"Solving with {default_mip_solver}",
        "Solved: optimal",
        "Done: optimal, 1 solution",
    ]

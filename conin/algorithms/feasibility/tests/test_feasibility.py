"""Tests of is_feasible."""

import functools
import pytest

from conin.examples.tests.expected import expected_states
from conin.algorithms.feasibility import is_feasible, partial_is_feasible
from conin.algorithms.feasibility.checks import mvr_accepts
from conin.constrained_models import ConstrainedGraphicalModel
from conin.constraints import (
    FactorOracleConstraint,
    OracleConstraint,
    mvr_constraint_fn,
    pyomo_constraint_fn,
    toulbar2_constraint_fn,
)
from conin.constraints.mvr import (
    HomMVR,
    InhomMVR,
    mvr_forbid_state,
    mvr_timerange,
    mvr_visit_state,
)
from conin.exceptions import InvalidInputError
from conin.util import try_import

import conin.examples.bayesian_network as bn_examples
import conin.examples.dynamic_bayesian_network as dbn_examples
import conin.examples.hidden_markov_model as hmm_examples
import conin.examples.markov_network as mn_examples
from conin.examples.tests.builders import in_family, in_family_of

with try_import() as smoek_available:
    import smoek  # noqa: F401

require_smoek = pytest.mark.skipif(not smoek_available, reason="smoek not installed")


# ---------------------------------------------------------------------
# MN / BN / DBN
# ---------------------------------------------------------------------


def test_mn_factor_oracle():
    mn = mn_examples.abc_mn()
    for nodes in [["A", "B"], ["A", "B", "C"]]:
        c = FactorOracleConstraint(func=lambda s: s["A"] != s["B"], nodes=nodes)
        cmodel = ConstrainedGraphicalModel(mn, c)
        assert is_feasible(cmodel, {"A": 0, "B": 1, "C": 0})
        assert not is_feasible(cmodel, {"A": 1, "B": 1, "C": 0})


@pytest.mark.parametrize(
    "cls, pgm",
    [
        (ConstrainedGraphicalModel, lambda: mn_examples.abc_mn()),
        (
            ConstrainedGraphicalModel,
            lambda: bn_examples.cancer_bn(),
        ),
    ],
)
def test_oracle_constraints_are_rejected_without_an_oracle_representation(cls, pgm):
    # No representation of an MN or BN is registered for the "oracle" family,
    # so the constrained model refuses it (use FactorOracleConstraint).
    with pytest.raises(
        InvalidInputError, match="does not support constraint family 'oracle'"
    ):
        cls(pgm(), OracleConstraint(func=lambda s: True))


def test_factor_oracle_sees_only_its_scope():
    seen = []

    def func(states):
        seen.append(dict(states))
        return True

    mn = mn_examples.abc_mn()
    cmodel = ConstrainedGraphicalModel(
        mn, FactorOracleConstraint(func=func, nodes=["C", "A"])
    )
    assert is_feasible(cmodel, {"A": 0, "B": 1, "C": 2})
    assert seen == [{"C": 2, "A": 0}]


def test_all_constraints_must_hold():
    mn = mn_examples.abc_mn()
    cmodel = ConstrainedGraphicalModel(
        mn,
        [
            FactorOracleConstraint(func=lambda s: s["A"] == 0, nodes=["A"]),
            FactorOracleConstraint(func=lambda s: s["B"] == 0, nodes=["B"]),
        ],
    )
    assert is_feasible(cmodel, {"A": 0, "B": 0, "C": 0})
    assert not is_feasible(cmodel, {"A": 0, "B": 1, "C": 0})
    assert not is_feasible(cmodel, {"A": 1, "B": 0, "C": 0})


def test_bn_example_solution_is_feasible():
    example = in_family(bn_examples.cancer_dyspnoea_xray_differ_bn(), "factor_oracle")
    assert is_feasible(example, expected_states("cancer_dyspnoea_xray_differ_bn"))


def test_dbn_example_solution_is_feasible():
    example = in_family(dbn_examples.simple1_steady_dbn(), "factor_oracle")
    assert is_feasible(example, expected_states("simple1_steady_dbn"))
    states = dict(expected_states("simple1_steady_dbn"))
    states["B", 1] = 1 - states["B", 1]
    assert not is_feasible(example, states)


def test_dbn_callable_scope_sees_data_T():
    """Callable node scopes see data = Munch(T), as for variable elimination."""
    cmodel = in_family(dbn_examples.simple1_steady_dbn(), "factor_oracle")
    a = {(n, t): 0 for n in "AB" for t in range(3)}
    assert is_feasible(cmodel, a)
    a["A", 2] = 1
    # The predicate only compares t=0 and t=1.
    assert is_feasible(cmodel, a)
    a["A", 1] = 1
    assert not is_feasible(cmodel, a)


def test_factor_oracle_scope_outside_assignment():
    mn = mn_examples.abc_mn()
    cmodel = ConstrainedGraphicalModel(
        mn, FactorOracleConstraint(func=lambda s: True, nodes=["A", "D"])
    )
    with pytest.raises(InvalidInputError, match="not in the assignment"):
        is_feasible(cmodel, {"A": 0, "B": 0, "C": 0})


@pytest.mark.parametrize("decorator", [pyomo_constraint_fn, toulbar2_constraint_fn])
def test_pyomo_toulbar2_not_supported(decorator):
    @decorator()
    def c(model):
        pass

    pgm = bn_examples.cancer_bn()
    cmodel = ConstrainedGraphicalModel(pgm, c)
    a = {"Cancer": 1, "Dyspnoea": 0, "Pollution": 0, "Smoker": 1, "Xray": 1}
    with pytest.raises(NotImplementedError, match="optimization feasibility"):
        is_feasible(cmodel, a)


def test_bad_assignment():
    cmodel = ConstrainedGraphicalModel(bn_examples.cancer_bn())
    with pytest.raises(InvalidInputError, match="missing"):
        is_feasible(cmodel, {"Cancer": 1})


@require_smoek
def test_bn_smoek():
    cmodel = in_family(bn_examples.cancer_dyspnoea_xray_differ_bn(), "smoek")
    a = {"Cancer": 1, "Dyspnoea": 0, "Pollution": 0, "Smoker": 1, "Xray": 1}
    assert is_feasible(cmodel, a)
    assert not is_feasible(cmodel, {**a, "Xray": 0})


@require_smoek
def test_dbn_smoek():
    cmodel = in_family(dbn_examples.simple1_steady_dbn(), "smoek")
    a = {("A", 0): 0, ("A", 1): 0, ("B", 0): 1, ("B", 1): 1}
    assert is_feasible(cmodel, a)
    assert not is_feasible(cmodel, {**a, ("A", 1): 1})


# ---------------------------------------------------------------------
# HMM
# ---------------------------------------------------------------------


@pytest.mark.parametrize(
    "factory",
    [
        functools.partial(in_family_of, hmm_examples.sticky_h0_count_hmm, "oracle"),
        functools.partial(
            in_family_of, hmm_examples.sticky_h0_count_hmm, "factor_oracle"
        ),
    ],
    ids=["oracle", "factor_oracle"],
)
def test_hmm_oracle_and_factor_oracle(factory):
    """is_feasible on a constrained HMM used to call every constraint
    with {t: h}, which is wrong for factor oracles (their nodes are ("H", t))."""
    cmodel = factory()
    assert not is_feasible(cmodel, ["h0"] * 9)
    assert is_feasible(cmodel, ["h0"] * 10)
    assert is_feasible(cmodel, ["h0"] * 12 + ["h1"])
    assert not is_feasible(cmodel, ["h0"] * 13)


def test_hmm_dict_sequence():
    cmodel = in_family(hmm_examples.sticky_h0_count_hmm(), "oracle")
    assert is_feasible(cmodel, {t: "h0" for t in range(11)})


def test_hmm_factor_oracle_on_observed_nodes():
    def nodes(data):
        for t in data.T:
            yield ("H", t)
            yield ("E", t)

    c = FactorOracleConstraint(
        func=lambda s: all(
            (s["H", t] == "h0") == (s["E", t] == "o0") for t in range(len(s) // 2)
        ),
        nodes=nodes,
    )
    cmodel = ConstrainedGraphicalModel(hmm_examples.sticky_hmm(), c)
    assert is_feasible(cmodel, ["h0", "h1"], ["o0", "o1"])
    assert not is_feasible(cmodel, ["h0", "h1"], ["o0", "o0"])
    with pytest.raises(InvalidInputError, match="not in the assignment"):
        is_feasible(cmodel, ["h0", "h1"])


def test_hmm_mvr():
    """is_feasible on a constrained HMM used to call MVRs with {t: h}."""
    hmm = hmm_examples.sticky_hmm()
    cmodel = ConstrainedGraphicalModel(hmm, [mvr_forbid_state(hmm, ["h1"])])
    assert is_feasible(cmodel, ["h0"] * 5)
    assert not is_feasible(cmodel, ["h0", "h1", "h0"])


def test_hmm_mvr_constraint_factory_sees_data():
    seen = []

    @mvr_constraint_fn()
    def visit(hmm, data):
        seen.append(data)
        return mvr_visit_state(hmm, ["h1"])

    cmodel = ConstrainedGraphicalModel(hmm_examples.sticky_hmm(), visit, data={"x": 1})
    assert is_feasible(cmodel, ["h0", "h1"])
    assert not is_feasible(cmodel, ["h0", "h0"])
    assert seen == [{"x": 1}, {"x": 1}]


def test_hmm_mvr_time_range():
    hmm = hmm_examples.sticky_hmm()
    mvr = mvr_timerange(mvr_forbid_state(hmm, ["h1"]), [1, 2])
    cmodel = ConstrainedGraphicalModel(hmm, [mvr])
    assert is_feasible(cmodel, ["h1", "h0", "h0", "h1"])
    assert not is_feasible(cmodel, ["h0", "h0", "h1", "h0"])
    with pytest.raises(InvalidInputError, match="exceeds"):
        is_feasible(cmodel, ["h0", "h0"])


def test_hmm_recursive():
    cmodel = in_family(hmm_examples.sticky_h0_count_hmm(), "recursive")
    assert not is_feasible(cmodel, ["h0"] * 9)
    assert is_feasible(cmodel, ["h0"] * 10)
    assert is_feasible(cmodel, ["h0"] * 12 + ["h1"] * 3)
    assert not is_feasible(cmodel, ["h0"] * 13)
    # Only ``feasible`` decides; ``feasible_partial`` is a pruning test.
    assert is_feasible(cmodel, dict(enumerate(["h1"] + ["h0"] * 11)))


def test_hmm_pyomo_not_supported():
    with pytest.raises(NotImplementedError, match="optimization feasibility"):
        is_feasible(hmm_examples.sticky_h0_count_hmm(family="pyomo"), ["h0"] * 3)


def test_hmm_bad_sequence():
    cmodel = in_family(hmm_examples.sticky_h0_count_hmm(), "oracle")
    with pytest.raises(InvalidInputError, match="not a hidden state"):
        is_feasible(cmodel, ["hx"])


@require_smoek
def test_hmm_smoek():
    cmodel = in_family(hmm_examples.sticky_h0_count_hmm(), "smoek")
    assert not is_feasible(cmodel, ["h0"] * 9)
    assert is_feasible(cmodel, ["h0"] * 10)
    assert not is_feasible(cmodel, ["h0"] * 13)


# ---------------------------------------------------------------------
# mvr_accepts
# ---------------------------------------------------------------------


def _parity_mvr(time_range=None):
    """Accepts iff the window has an even number of "b"s."""
    return HomMVR(
        hidden_states=["a", "b"],
        mediation_states=["even", "odd"],
        ini={"a": "even", "b": "odd"},
        upd={
            ("even", "a"): "even",
            ("even", "b"): "odd",
            ("odd", "a"): "odd",
            ("odd", "b"): "even",
        },
        evl={"even": True, "odd": False},
        time_range=time_range,
    )


def test_mvr_accepts_hom():
    mvr = _parity_mvr()
    assert mvr_accepts(mvr, ["a", "a"])
    assert mvr_accepts(mvr, ["b", "a", "b"])
    assert not mvr_accepts(mvr, ["b", "a", "a"])


def test_mvr_accepts_window():
    mvr = _parity_mvr([1, 2])
    assert mvr_accepts(mvr, ["b", "b", "b", "a"])
    assert not mvr_accepts(mvr, ["a", "b", "a", "a"])


def test_mvr_accepts_inhom():
    """Accepts iff the last state of the window is "b"."""
    mvr = InhomMVR(
        hidden_states=["a", "b"],
        mediation_states=[[f"t{t}a", f"t{t}b"] for t in range(3)],
        ini={"a": "t0a", "b": "t0b"},
        upd=[
            {(m, h): f"t{t + 1}{h}" for m in [f"t{t}a", f"t{t}b"] for h in "ab"}
            for t in range(2)
        ],
        evl=[{f"t{t}a": False, f"t{t}b": True} for t in range(3)],
    )
    assert mvr_accepts(mvr, ["a", "a", "b"])
    assert not mvr_accepts(mvr, ["b", "b", "a"])
    with pytest.raises(InvalidInputError, match="too short"):
        mvr_accepts(mvr, ["a"] * 4)


def test_mvr_accepts_unknown_state():
    with pytest.raises(InvalidInputError, match="not one of the MVR"):
        mvr_accepts(_parity_mvr(), ["a", "c"])


def test_hmm_oracle():
    # The oracle accepts exactly 10..12 hidden "h0" states.
    cmodel = in_family(hmm_examples.sticky_h0_count_hmm(), "oracle")
    assert not is_feasible(cmodel, ["h0"] * 9)
    assert is_feasible(cmodel, ["h0"] * 11)
    assert not is_feasible(cmodel, ["h0"] * 15)


def test_hmm_partial_is_feasible():
    cmodel = in_family(hmm_examples.sticky_h0_count_hmm(), "oracle")
    for seq, T, expected in [
        (["h0"] * 9, 9, False),
        (["h0"] * 9, 100, True),
        (["h0"] * 11, 11, True),
        (["h0"] * 11, 100, True),
        (["h0"] * 15, 15, False),
        (["h0"] * 15, 100, False),
    ]:
        assert partial_is_feasible(cmodel, T=T, seq=seq) is expected


# ---------------------------------------------------------------------
# Dispatch
# ---------------------------------------------------------------------


def test_constrained_models_have_no_feasibility_methods():
    # The checks moved to conin.algorithms.feasibility.
    assert not hasattr(ConstrainedGraphicalModel, "is_feasible")
    assert not hasattr(ConstrainedGraphicalModel, "partial_is_feasible")


def test_is_feasible_needs_a_constrained_model():
    with pytest.raises(TypeError, match="needs a ConstrainedGraphicalModel"):
        is_feasible(mn_examples.abc_mn(), {"A": 0, "B": 0, "C": 0})


def test_observed_is_only_for_hmms():
    cmodel = ConstrainedGraphicalModel(mn_examples.abc_mn())
    with pytest.raises(InvalidInputError, match="only used for HMMs"):
        is_feasible(cmodel, {"A": 0, "B": 0, "C": 0}, ["o0"])


def test_partial_is_feasible_is_for_constrained_hmms_only():
    cmodel = ConstrainedGraphicalModel(mn_examples.abc_mn())
    with pytest.raises(
        TypeError, match="only defined for a constrained HiddenMarkovModel"
    ):
        partial_is_feasible(cmodel, T=3, seq=[0])


def test_library_constraints_are_checked():
    import conin.constraints.library as L

    hmm = hmm_examples.sticky_hmm()
    a, b = hmm.hidden_states[:2]
    cmodel = ConstrainedGraphicalModel(hmm, [L.final_state_is(b)])
    assert is_feasible(cmodel, [a, a, b])
    assert not is_feasible(cmodel, [a, b, a])
    assert partial_is_feasible(
        ConstrainedGraphicalModel(hmm, [L.state_never_occurs(b)]), T=3, seq=[a]
    )
    assert not partial_is_feasible(
        ConstrainedGraphicalModel(hmm, [L.state_never_occurs(b)]), T=3, seq=[b]
    )

"""The ``learn`` entry point: dispatch, options, constraints and progress."""

import pytest

from conin.algorithms.inference import map_query
from conin.algorithms.learning import LEARN_METHODS, learn
from conin.constrained_models import ConstrainedGraphicalModel
from conin.constraints.mvr.tests.mvr_builders import make_forbid_mvr
from conin.examples.tests.builders import in_family
from conin.exceptions import InvalidInputError
from conin.graphical_models import HiddenMarkovModel
from conin.options import MCEMLearnOptions
from conin.tests.optional import needs_torch
from conin.util.progress import messages
import conin.examples.hidden_markov_model as tc

OBSERVED = ["o0", "o1", "o1", "o0", "o1", "o0"]
MVR_METHODS = ["mvr_baum_welch", "mvr_generalized_em"]


def _mvr_model():
    hmm = tc.sticky_hmm()
    mvr = make_forbid_mvr(hidden_states=hmm.hidden_states, forbidden_state="h1")
    return ConstrainedGraphicalModel(hmm, [mvr])


def test_learn_methods():
    assert LEARN_METHODS == ("mvr_baum_welch", "mvr_generalized_em", "mcem")


@needs_torch
@pytest.mark.parametrize("method", MVR_METHODS)
def test_mvr_learners_keep_the_constraints(method):
    # The learners returned the bare HMM, so the constraints were lost.
    cmodel = _mvr_model()
    results = learn(cmodel, [OBSERVED], method=method, max_iterations=2)
    assert isinstance(results.model, ConstrainedGraphicalModel)
    assert results.model.constraints == cmodel.constraints
    assert results.model.model is not cmodel.model
    assert list(results.model.model.hidden_states) == list(cmodel.model.hidden_states)
    # The learned model goes straight into a query under the same constraints.
    solution = map_query(results.model, method="mvr_viterbi", evidence=OBSERVED)
    assert "h1" not in solution.solution.states


def test_mcem_keeps_the_constraints():
    cmodel = in_family(tc.sticky_h0_count_hmm(), "oracle")
    results = learn(cmodel, [["o0"] * 11], method="mcem", max_iterations=2, rng=0)
    assert results.model.constraints == cmodel.constraints
    assert isinstance(results.model.model, HiddenMarkovModel)


@pytest.mark.parametrize(
    "method", [pytest.param(m, marks=needs_torch) for m in MVR_METHODS] + ["mcem"]
)
def test_a_bare_hmm_gives_a_bare_hmm(method):
    results = learn(tc.sticky_hmm(), [OBSERVED], method=method, max_iterations=2)
    assert isinstance(results.model, HiddenMarkovModel)


@pytest.mark.parametrize(
    "method", [pytest.param(m, marks=needs_torch) for m in MVR_METHODS] + ["mcem"]
)
def test_progress(method, capsys):
    learn(
        tc.sticky_hmm(),
        [OBSERVED],
        method=method,
        max_iterations=2,
        tolerance=0,
        progress=True,
    )
    lines = messages(capsys.readouterr().out)
    objective = "samples' log-probability" if method == "mcem" else "log-likelihood"
    assert lines[0] == f"learn(method={method!r}) on 1 sequence"
    assert [line.split(":")[0] for line in lines[1:-1]] == [
        f"Iteration {i}" for i in range(len(lines) - 2)
    ]
    assert all(objective in line for line in lines[1:-1])
    assert lines[-1] == "Done: fixed_iterations after 2 iterations"


@pytest.mark.parametrize(
    "method", [pytest.param(m, marks=needs_torch) for m in MVR_METHODS] + ["mcem"]
)
def test_quiet_by_default(method, capsys):
    learn(tc.sticky_hmm(), [OBSERVED], method=method, max_iterations=2)
    assert capsys.readouterr().out == ""


def test_method_is_checked():
    with pytest.raises(InvalidInputError, match="Unsupported learning method"):
        learn(tc.sticky_hmm(), [OBSERVED], method="baum_welch")
    with pytest.raises(TypeError, match="method"):
        learn(tc.sticky_hmm(), [OBSERVED])


def test_model_must_be_an_hmm():
    import conin.examples.markov_network as mn

    with pytest.raises(TypeError, match="HiddenMarkovModel"):
        learn(mn.abc_mn(), [OBSERVED], method="mcem")


@pytest.mark.parametrize("method", LEARN_METHODS)
def test_unsupported_constraint_family_raises_before_learning(method):
    # Recursive constraints have neither an MVR nor an oracle representation.
    cmodel = in_family(tc.sticky_h0_count_hmm(), "recursive")
    with pytest.raises(InvalidInputError, match="representation is available"):
        learn(cmodel, [OBSERVED], method=method)


@pytest.mark.parametrize(
    "method, old",
    [
        ("mvr_baum_welch", "max_iter"),
        ("mvr_baum_welch", "tol"),
        ("mvr_baum_welch", "verbose"),
        ("mvr_generalized_em", "inner_max_iter"),
        ("mvr_generalized_em", "inner_tol"),
        ("mcem", "convergence_tolerance"),
    ],
)
def test_old_option_names_raise(method, old):
    with pytest.raises(TypeError, match=f"Unexpected options for learn.*: {old} "):
        learn(tc.sticky_hmm(), [OBSERVED], method=method, **{old: 1})


def test_options_object():
    options = MCEMLearnOptions(max_iterations=1, rng=0)
    results = learn(tc.sticky_hmm(), [OBSERVED], method="mcem", options=options)
    assert results.iterations == 1
    with pytest.raises(TypeError, match="not both"):
        learn(tc.sticky_hmm(), [OBSERVED], method="mcem", options=options, rng=0)


def test_update_takes_a_list():
    from conin.options import MVRBaumWelchLearnOptions

    assert MVRBaumWelchLearnOptions(update=["start"]).update == ("start",)

"""MAP queries with toulbar2 on its representations (moved from the representation tests)."""

import os

import pytest

import conin.io
import conin.examples.bayesian_network as bex
import conin.examples.dynamic_bayesian_network as dex
import conin.examples.hidden_markov_model as hex_
import conin.examples.markov_network as mex
from conin.examples.tests.expected import expected_states
from conin.constrained_models import ConstrainedGraphicalModel
from conin.constraints import toulbar2_constraint_fn
from conin.algorithms.map.full_map import fmap_query
from conin.util.progress import messages
from conin.util import try_import

with try_import() as pytoulbar2_available:
    import pytoulbar2


skipif_toulbar2_not_available = pytest.mark.skipif(
    not pytoulbar2_available, reason="pytoulbar2 not installed"
)


@skipif_toulbar2_not_available
@pytest.mark.parametrize("name", ["small.cfn", "cancer_mn_compressed.cfn.gz"])
def test_fmap_query_after_reading_a_cfn_file_with_pytoulbar2(name):
    # pytoulbar2 keeps the format of the last file it read in global options
    # (cfn, gz, ...); before they were reset, a toulbar2 query after a user had
    # read a .cfn file failed with "wrong problem file format".
    filename = os.path.join(os.path.dirname(conin.io.__file__), "tests", name)
    m = pytoulbar2.CFN(verbose=-1)
    m.Read(filename)
    results = fmap_query(mex.abc_mn(), method="toulbar2")
    assert results.solution.states == expected_states("abc_mn")


@skipif_toulbar2_not_available
def test_write_uai_file_uses_the_exact_path(tmp_path):
    # The toulbar2 path writes exactly the given file, also in a dotted
    # directory.
    d = tmp_path / "a.b"
    d.mkdir()
    filename = str(d / "out.uai")
    results = fmap_query(mex.abc_mn(), method="toulbar2", write_uai_file=filename)
    assert os.path.exists(filename)
    assert results.solution.states == expected_states("abc_mn")


_VERBOSE_CASES = [
    (mex.abc_mn, {}),
    (bex.cancer_bn, {}),
    (dex.weather_dbn, dict(stop=2)),
    (hex_.sticky_hmm, dict(evidence=["o0", "o1", "o1"])),
]


@skipif_toulbar2_not_available
@pytest.mark.parametrize("example,kwds", _VERBOSE_CASES)
def test_solver_output_shows_toulbar2s_output(example, kwds, capfd):
    # solver_output=True is toulbar2's verbosity 0; the default (-1) prints
    # nothing.
    pgm = example()
    pgm = getattr(pgm, "pgm", pgm)
    expected = fmap_query(pgm, method="toulbar2", **kwds).solution.states
    assert "Optimum" not in capfd.readouterr().out
    results = fmap_query(pgm, method="toulbar2", solver_output=True, **kwds)
    assert "Optimum" in capfd.readouterr().out
    assert results.solution.states == expected


@skipif_toulbar2_not_available
def test_progress_prints_the_steps(capsys):
    fmap_query(mex.abc_mn(), method="toulbar2", progress=True)
    out = capsys.readouterr().out
    assert messages(out) == [
        "fmap_query(method='toulbar2') on the 'toulbar2' representation",
        "Building the toulbar2 model",
        "Built: 3 variables",
        "Solving with toulbar2",
        "Solved: optimal",
        "Done: optimal, 1 solution",
    ]
    assert "Optimum" not in out


@pytest.mark.parametrize("old", [dict(verbose=0), dict(verbose=-1)])
def test_verbose_is_not_an_option(old):
    with pytest.raises(TypeError, match="solver_output"):
        fmap_query(mex.abc_mn(), method="toulbar2", **old)


@skipif_toulbar2_not_available
def test_add_function_with_infinite_cost_is_a_hard_constraint():
    # As toulbar2_constraint_fn documents: a large finite cost can be cheaper
    # than the model's (scaled) costs, so only float("inf") is sure to forbid.
    mn = mex.abc_mn()
    assert fmap_query(mn, method="toulbar2").solution.states["A"] == 2

    @toulbar2_constraint_fn()
    def a_is_not_2(model, data):
        a = model.V["A"]
        forbidden = model.V("A", 2)[1]
        costs = [
            float("inf") if i == forbidden else 0 for i in range(len(model.states[a]))
        ]
        model.AddFunction([a], costs)

    constrained = ConstrainedGraphicalModel(mn, constraints=[a_is_not_2])
    states = fmap_query(constrained, method="toulbar2").solution.states
    # The best assignment with A = 0 or A = 1.
    a, best = max(
        (
            (a, fmap_query(mn, method="toulbar2", evidence={"A": a}).solution)
            for a in (0, 1)
        ),
        key=lambda pair: pair[1].log_potential,
    )
    assert states == {"A": a, **best.states}


@skipif_toulbar2_not_available
def test_unknown_options_still_raise():
    with pytest.raises(TypeError):
        fmap_query(mex.abc_mn(), method="toulbar2", no_such_option=1)


@pytest.mark.parametrize(
    "example,kwds",
    [
        (mex.abc_mn, {}),
        (bex.cancer_bn, {}),
        (dex.weather_dbn, dict(stop=2)),
        (hex_.sticky_hmm, dict(evidence=["o0", "o1"])),
    ],
    ids=["mn", "bn", "dbn", "hmm"],
)
def test_pytoulbar2_not_available(monkeypatch, example, kwds):
    import conin.algorithms.map.full_map.toulbar2.solve as mod

    monkeypatch.setattr(mod, "pytoulbar2_available", False)
    pgm = example()
    pgm = getattr(pgm, "pgm", pgm)
    with pytest.raises(ImportError, match="needs pytoulbar2"):
        fmap_query(pgm, method="toulbar2", **kwds)

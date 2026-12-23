"""``progress=True`` in load_model and save_model, and the removed flags."""

import os.path

import pytest

from conin.io import load_model, load_uai, save_model, save_uai
from conin.util.progress import messages

cwd = os.path.dirname(__file__)
ASIA = os.path.join(cwd, "asia.uai")


def test_load_model_progress(capsys):
    load_model(ASIA, progress=True)
    assert messages(capsys.readouterr().out) == [
        f"Loading {ASIA}",
        "Loaded a DiscreteBayesianNetwork",
    ]


def test_save_model_progress(capsys, tmp_path):
    pgm = load_model(ASIA)
    name = str(tmp_path / "asia.bif")
    save_model(pgm, name, progress=True)
    assert messages(capsys.readouterr().out) == [
        f"Saving a DiscreteBayesianNetwork to {name}",
        "Saved",
    ]


def test_io_quiet_by_default(capsys, tmp_path):
    save_model(load_model(ASIA), str(tmp_path / "asia.uai"))
    assert capsys.readouterr().out == ""


@pytest.mark.parametrize(
    "call",
    [
        lambda tmp: load_model(ASIA, quiet=True),
        lambda tmp: save_model(load_model(ASIA), str(tmp / "a.uai"), quiet=True),
        lambda tmp: save_uai(load_model(ASIA), str(tmp / "a.uai"), quiet=True),
        lambda tmp: load_uai(ASIA, verbose=True),
    ],
)
def test_removed_flags(call, tmp_path):
    with pytest.raises(TypeError, match="unexpected keyword argument"):
        call(tmp_path)

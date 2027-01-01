from collections.abc import Callable
from typing import Any

from conin.exceptions import InvalidInputError
from conin.constrained_models import ConstrainedGraphicalModel
from conin.graphical_models import GraphicalModel

from .uai import load_uai
from .cfn import load_cfn
from .json_format import load_json
from .bif import load_bif
from .text import read_text
from conin.util.progress import Progress

# The CONIN loaders, by suffix: each takes string= (and the options).
_LOADERS: dict[str, Callable[..., GraphicalModel | ConstrainedGraphicalModel]] = {
    ".uai": lambda string, **options: load_uai(string=string, **options),
    ".cfn": lambda string, **options: load_cfn(string=string, **options),
    ".json": lambda string, **options: load_json(string=string, **options),
    ".bif": lambda string, **options: load_bif(string=string, **options),
}


def load_model(
    name: str, model_type: str = "conin", progress: bool = False, **options: Any
) -> GraphicalModel | ConstrainedGraphicalModel:
    """Load a probabilistic graphical model from a file.

    Parameters
    ----------
    name : str
        Model file name.  CONIN models can be loaded from ``.uai``, ``.bif``
        (Bayesian networks; see :func:`conin.io.load_bif`), Toulbar2
        ``.cfn`` and CONIN ``.json`` (hidden Markov models) files,
        optionally gzipped (``.uai.gz``, ...).
    model_type : str, optional
        The type of model to create: only ``"conin"`` (the default).
    progress : bool, optional
        Print a line, with the seconds since the call started, when loading
        starts and when it is done (``[    0.00 s] Loading ...``), as
        :func:`~conin.algorithms.map.map_query` does.
    **options
        Format-specific options for CONIN models.  CFN files accept
        ``cost_scale``; see
        :func:`conin.io.cfn.load_cfn`.

    Raises
    ------
    FileNotFoundError
        If the file does not exist.
    InvalidInputError
        For an unknown ``model_type`` or file suffix.
    ModelFileError
        If the file content is malformed or does not describe a valid model.
    NotImplementedError
        For a BIF variable that is not discrete.
    """

    if model_type == "conin":
        say = Progress(progress)
        say(f"Loading {name}")
        model = load_conin_model(name, **options)
        say(f"Loaded a {type(model).__name__}")
        return model

    raise InvalidInputError(f"Unexpected model type: {model_type!r} (expected 'conin')")


def load_conin_model(
    name: str, **options: Any
) -> GraphicalModel | ConstrainedGraphicalModel:
    """Load a CONIN model from a UAI, BIF, Toulbar2 CFN or CONIN JSON file.

    Parameters
    ----------
    name : str
        Name of a ``.uai``, ``.bif``, ``.cfn`` or ``.json`` file, optionally
        gzipped (``.uai.gz``, ``.bif.gz``, ``.cfn.gz``, ``.json.gz``).
    **options
        Additional options passed to the format-specific loader.  CFN files
        accept ``cost_scale``; see
        :func:`conin.io.cfn.load_cfn`.

    Raises
    ------
    FileNotFoundError, InvalidInputError, ModelFileError
        As for :func:`load_model`.
    """
    base = name[: -len(".gz")] if name.endswith(".gz") else name
    loader = next((f for s, f in _LOADERS.items() if base.endswith(s)), None)
    if loader is None:
        raise InvalidInputError(
            f"Cannot load a conin model from {name}: unknown file suffix "
            f"(expected one of {', '.join(_LOADERS)}, optionally with .gz)"
        )
    return loader(read_text(name), **options)

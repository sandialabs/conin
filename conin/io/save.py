import gzip
from typing import Any

from conin.graphical_models import GraphicalModel

from conin.exceptions import InvalidInputError
from conin.util.progress import Progress
from .uai import save_uai
from .json_format import save_json
from .bif import save_bif


def save_model(
    pgm: GraphicalModel, name: str, model_type: str = "conin", progress: bool = False
) -> None:
    """Save a probabilistic graphical model to a file.

    Parameters
    ----------
    pgm
        The model: a CONIN ``DiscreteBayesianNetwork``,
        ``DynamicDiscreteBayesianNetwork``, ``DiscreteMarkovNetwork`` or
        ``HiddenMarkovModel``.
    name : str
        Output file name. CONIN models are saved as ``.uai`` files (see
        :func:`conin.io.save_uai`), as ``.json`` or ``.json.gz`` files
        (hidden Markov models; see :func:`conin.io.save_json`) or as
        ``.bif`` or ``.bif.gz`` files (Bayesian networks; see
        :func:`conin.io.save_bif`).
    model_type : str, optional
        Only ``"conin"`` (the default).
    progress : bool, optional
        Print a line, with the seconds since the call started, when saving
        starts and when it is done (``[    0.00 s] Saving ...``), as
        :func:`~conin.algorithms.map.map_query` does.

    Raises
    ------
    InvalidInputError
        For an unknown ``model_type`` or file suffix, or (BIF) node or
        state names that can't be told apart once written.
    TypeError
        For a model the format cannot hold.
    """

    if model_type == "conin":
        say = Progress(progress)
        say(f"Saving a {type(pgm).__name__} to {name}")
        save_conin_model(pgm, name)
        say("Saved")
        return

    raise InvalidInputError(f"Unexpected model type: {model_type!r} (expected 'conin')")


# pgm is Any: each format's saver checks that it can hold the model.
def save_conin_model(pgm: Any, name: str) -> None:
    if name.endswith(".uai"):
        return save_uai(pgm, name)

    if name.endswith(".json"):
        return save_json(pgm, name)

    for suffix, save in ((".json", save_json), (".bif", save_bif)):
        if name.endswith(suffix + ".gz"):
            text = save(pgm)
            with gzip.open(name, "wt", encoding="utf-8") as f:
                f.write(text)
            return

    if name.endswith(".bif"):
        return save_bif(pgm, name)

    raise InvalidInputError(
        f"Cannot save conin model.  Unknown format specified by filename suffix: {name}"
    )

"""Import pgmpy when a converter is called (it is slow to import: it imports torch)."""

import importlib


def import_pgmpy(module):
    """Import and return the pgmpy module ``module`` (e.g. ``"pgmpy.models"``).

    Raises
    ------
    ImportError
        If pgmpy is not installed.
    """
    try:
        return importlib.import_module(module)
    except ImportError as e:
        raise ImportError("Converting to or from pgmpy models requires pgmpy") from e

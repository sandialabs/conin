"""Conversion between CONIN and pgmpy models.

pgmpy is optional: this package imports without it, and pgmpy is imported
only when a converter is called (``ImportError`` if it is not installed).
Nothing else in CONIN uses this package: CONIN's algorithms take CONIN models
only, so convert a pgmpy model with :func:`convert_pgmpy_to_conin` first.
"""

from .to_conin import convert_pgmpy_to_conin
from .to_pgmpy_bn import convert_conin_to_pgmpy_bn
from .to_pgmpy_mn import convert_conin_to_pgmpy_mn

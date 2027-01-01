"""Options of CONIN's tasks: one validated class per (task, method).

A task is a kind of query or algorithm (``"full_map"`` for
:func:`~conin.algorithms.map.full_map.fmap_query`, ``"marginal_map"`` for
:func:`~conin.algorithms.map.marginal_map.mmap_query`, ``"log_probability"`` for
:func:`~conin.algorithms.scoring.log_probability_query`, ``"learn"`` for
:func:`~conin.algorithms.learning.learn`); each task's classes
are in its module (:mod:`.full_map`, :mod:`.marginal_map`, :mod:`.scoring`, :mod:`.learning`), each listing all its
options, and :data:`OPTIONS` maps ``(task, method)`` to its class.

Users pass options as keywords (``fmap_query(..., solver="glpk")``) or as an
object (``fmap_query(..., options=IntegerProgramMapOptions(solver="glpk"))``).
Each field says when it applies (``applies=``, see :mod:`conin.options.when`):

* an unknown option raises ``TypeError`` when the options are built;
* an option set where it does not apply raises ``InvalidInputError`` before
  the query runs (:func:`start`);
* CONIN reading an option that does not apply, or not reading one that does,
  raises :class:`OptionsBugError` (:func:`finish`): the table and the code
  disagree.
"""

from .base import Options, OptionsBugError, finish, opt, start
from .docs import options_table
from .full_map import (
    AStarMapOptions,
    IntegerProgramMapOptions,
    MVRViterbiMapOptions,
    Toulbar2MapOptions,
    VariableEliminationMapOptions,
    ViterbiMapOptions,
)
from .marginal_map import (
    MINLPMarginalMapOptions,
    VariableEliminationMarginalMapOptions,
)
from .learning import (
    MCEMLearnOptions,
    MVRBaumWelchLearnOptions,
    MVRGeneralizedEMLearnOptions,
)
from .registry import OPTIONS, parse, with_default
from .scoring import VariableEliminationLogProbabilityOptions
from .when import Context, Not, OneOf, When

__all__ = [
    "AStarMapOptions",
    "Context",
    "IntegerProgramMapOptions",
    "MCEMLearnOptions",
    "MINLPMarginalMapOptions",
    "MVRBaumWelchLearnOptions",
    "MVRGeneralizedEMLearnOptions",
    "MVRViterbiMapOptions",
    "Not",
    "OPTIONS",
    "OneOf",
    "Options",
    "OptionsBugError",
    "Toulbar2MapOptions",
    "VariableEliminationLogProbabilityOptions",
    "VariableEliminationMapOptions",
    "VariableEliminationMarginalMapOptions",
    "ViterbiMapOptions",
    "When",
    "finish",
    "opt",
    "options_table",
    "parse",
    "start",
    "with_default",
]

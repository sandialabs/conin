"""Options of CONIN's tasks: one validated class per (task, method).

A task is a kind of query or algorithm (``"map"`` for
:func:`~conin.algorithms.inference.map_query`, ``"log_probability"`` for
:func:`~conin.algorithms.scoring.log_probability_query`, ``"learn"`` for
:func:`~conin.algorithms.learning.learn`, ``"sample"`` for
:func:`~conin.algorithms.sampling.sample`); each task's classes
are in its module (:mod:`.inference`, :mod:`.scoring`, :mod:`.learning`,
:mod:`.sampling`), each listing all its
options, and :data:`OPTIONS` maps ``(task, method)`` to its class.

Users pass options as keywords (``map_query(..., solver="glpk")``) or as an
object (``map_query(..., options=IntegerProgramMapOptions(solver="glpk"))``).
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
from .inference import (
    AStarMapOptions,
    IntegerProgramMapOptions,
    MVRViterbiMapOptions,
    Toulbar2MapOptions,
    VariableEliminationMapOptions,
    ViterbiMapOptions,
)
from .learning import (
    MCEMLearnOptions,
    MVRBaumWelchLearnOptions,
    MVRGeneralizedEMLearnOptions,
)
from .registry import OPTIONS, parse, with_default
from .sampling import (
    FFBSSampleOptions,
    ForwardSampleOptions,
    MVRFFBSSampleOptions,
    RejectionSampleOptions,
)
from .scoring import VariableEliminationLogProbabilityOptions
from .when import Context, Not, OneOf, When

__all__ = [
    "AStarMapOptions",
    "Context",
    "FFBSSampleOptions",
    "ForwardSampleOptions",
    "IntegerProgramMapOptions",
    "MCEMLearnOptions",
    "MVRBaumWelchLearnOptions",
    "MVRGeneralizedEMLearnOptions",
    "MVRFFBSSampleOptions",
    "MVRViterbiMapOptions",
    "Not",
    "OPTIONS",
    "OneOf",
    "Options",
    "OptionsBugError",
    "RejectionSampleOptions",
    "Toulbar2MapOptions",
    "VariableEliminationLogProbabilityOptions",
    "VariableEliminationMapOptions",
    "ViterbiMapOptions",
    "When",
    "finish",
    "opt",
    "options_table",
    "parse",
    "start",
    "with_default",
]

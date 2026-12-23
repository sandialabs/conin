"""The exceptions of CONIN, and which errors CONIN raises when.

* :class:`InvalidInputError` (a ``ValueError``): an argument has an invalid
  value, e.g. a model or constraint that is not valid, an unknown method,
  state or option value, or evidence that does not fit the model.
* ``TypeError``: an argument that should be a model (or constrained model)
  is of a class the function does not take, or a function is called with
  an option it does not take or the wrong number of arguments.
* ``KeyError``: a model is asked about a node it does not have
  (``states_of``, ``card``).
* ``ImportError``: an optional dependency (pgmpy, pytoulbar2, torch, smoek,
  or_topas, ...) is not installed.
* ``NotImplementedError`` (a ``RuntimeError``): the input is valid, but
  CONIN does not support it, e.g. a partial MAP query with a method other
  than variable elimination, or feasibility checks for Pyomo constraints.
* ``RuntimeError``: a computation failed, e.g. no MIP solver is installed,
  or a sampler gave up.

A MAP query whose solver fails, stops at a limit or finds fewer solutions
than asked for does not raise: its result says so (``status``,
``termination_condition`` and ``termination_message``, see
:mod:`conin.algorithms.inference.results`).

:mod:`conin.io` raises :class:`ModelFileError` for a file whose content is
malformed or invalid, and ``FileNotFoundError`` for a missing file.
"""


class InvalidInputError(ValueError):
    """An argument has an invalid value.

    It is a ``ValueError``, so callers that catch ``ValueError`` catch it
    too.
    """


class InfeasibleQueryError(InvalidInputError):
    """No assignment is feasible: the evidence or the constraints exclude all.

    Raised while a backend builds or searches a model that can then have no
    solution (e.g. observations of probability zero).  ``map_query`` (and
    ``mvr_viterbi``/``mvr_marginal_map``) return their no-solution result
    instead (``solution=None``; see
    :mod:`conin.algorithms.inference.results`), and ``sample`` its
    ``"infeasible"`` result.  The MVR queries that have no
    such result raise it when no path satisfies the constraints:
    ``mvr_satisfaction_probability`` (for a constraint other than the
    target), ``mvr_satisfaction_time``, ``mvr_stopped_sample``
    (also when ``min_length`` leaves no stopping time),
    ``mvr_forward_backward`` and ``learn`` with the MVR methods
    (prefixed with the sequence).  It is an ``InvalidInputError``, so callers
    that caught that error before still do.
    """


class ModelFileError(InvalidInputError):
    """A model file (or string) cannot be read: its content is malformed or invalid.

    Raised by :mod:`conin.io` for truncated or malformed UAI, CFN and JSON
    data, and for data that does not describe a valid model.  It is an
    ``InvalidInputError``, and so also a ``ValueError`` (what the readers
    raised before), so callers that caught either still do.  A missing file
    raises ``FileNotFoundError``.
    """

"""The ``learn`` entry point: fit an HMM to observations by EM.

Like :func:`~conin.algorithms.inference.map_query`, ``learn`` normalises the
model to a constrained model, validates the method's options
(:mod:`conin.options.learning`), checks that the method supports the
constraints (by building its representation), and runs the learner.  The
learned HMM comes back with the input's constraints.
"""

import dataclasses
from collections.abc import Callable, Iterable
from typing import Any

from conin.constrained_models import ConstrainedGraphicalModel
from conin.exceptions import InvalidInputError
from conin.graphical_models import HiddenMarkovModel
from conin.options import (
    Context,
    Options,
    finish as finish_options,
    parse,
    start as start_options,
)
from conin.representations.methods import check_method
from conin.util.progress import Progress, plural

from .oracle.mcem_hmm import _mcem
from .results import LearningResults

LEARN_METHODS = ("mvr_baum_welch", "mvr_generalized_em", "mcem")
"""The ``method`` values of :func:`learn`."""

# The representation each method reads its constraints from.
_REPRESENTATION = {
    "mvr_baum_welch": "mvr",
    "mvr_generalized_em": "mvr",
    "mcem": "oracle",
}


def learn(
    model: HiddenMarkovModel | ConstrainedGraphicalModel,
    observations: Iterable[Any],
    *,
    method: str,
    options: Options | None = None,
    **option_keywords: Any,
) -> LearningResults:
    """Fit the parameters of an HMM to observed sequences, under its constraints.

    The learners start from ``model`` (which is not changed) and run EM
    until the objective changes by less than ``tolerance`` or
    ``max_iterations`` is reached.

    ======================== ================================================ ===========
    ``method``               objective                                        constraints
    ======================== ================================================ ===========
    ``mvr_baum_welch``       ``sum_i log P(y_i, C)``: EM with the posterior   ``"mvr"``
                             restricted to the feasible paths (needs torch)
    ``mvr_generalized_em``   ``sum_i log P(y_i | C)``: generalized EM, with   ``"mvr"``
                             gradient steps for the start and transition
                             probabilities (needs torch)
    ``mcem``                 Monte Carlo EM: the E step samples feasible      any oracle
                             hidden sequences by rejection (one sequence)
    ======================== ================================================ ===========

    ``C`` is the event that every constraint holds.  Entries that are zero
    in the starting HMM stay zero with the MVR learners (they warn).

    Parameters
    ----------
    model : HiddenMarkovModel or ConstrainedGraphicalModel (of an HMM)
        The starting model; a bare HMM has no constraints.
    observations : list
        The observed sequences, each a list of labels.  The MVR learners
        also take a sparse ``{time: label}`` dict (with ``time_horizons``);
        ``mcem`` takes exactly one sequence.
    method : str
        The learner (see the table).
    options : conin.options.Options, optional
        The method options as one object; not with keywords.
    **option_keywords
        The method options, listed per method in the "Learning options"
        section of the learning API docs (:mod:`conin.options.learning`).
        Every learner takes ``max_iterations``, ``tolerance`` (``0`` runs
        exactly ``max_iterations`` iterations) and ``progress`` (print the
        objective of each iteration, with the seconds since the start, as
        ``map_query`` does).  An unknown option raises ``TypeError``.

    Returns
    -------
    LearningResults
        ``model``: the learned HMM with the constraints of ``model`` (a
        ``ConstrainedGraphicalModel``, or a bare ``HiddenMarkovModel`` if
        ``model`` was one), with the same state order.  ``history``: the
        objective at the start of each iteration (for ``mcem``, the
        samples' average ``log P(observed, hidden)`` under the HMM they were
        sampled from), so ``history[0]`` scores the starting model.
        ``iterations``: the number of updates.  The termination condition is
        ``"converged"``, ``"fixed_iterations"`` (``tolerance <= 0``),
        ``"max_iterations"`` (status ``"aborted"``) or, for
        ``mvr_generalized_em``, ``"stalled"`` (status ``"warning"``: the
        line search failed; the last accepted model is returned).  See
        :mod:`conin.algorithms.learning.results`.

    Raises
    ------
    InvalidInputError
        For an unknown ``method``, an invalid option value, no observations,
        a method that does not support the constraint family, an observation
        that is not an observable state, observations of probability zero
        under the starting HMM, or (``mcem``) not exactly one sequence.  ``InfeasibleQueryError`` (an
        ``InvalidInputError``) if no hidden path of a sequence satisfies the
        constraints; the message names the sequence.
    TypeError
        If ``model`` is not an HMM, or for an option the method does not take.
    ImportError
        If torch is not installed (the MVR learners).
    RuntimeError
        If ``mcem``'s rejection sampling gives up (the constraints reject
        every sample).

    Examples
    --------
    >>> from conin import HiddenMarkovModel, learn
    >>> hmm = HiddenMarkovModel(
    ...     start_probs={"a": 0.5, "b": 0.5},
    ...     transition_probs={("a", "a"): 0.9, ("a", "b"): 0.1,
    ...                       ("b", "a"): 0.1, ("b", "b"): 0.9},
    ...     emission_probs={("a", "x"): 0.8, ("a", "y"): 0.2,
    ...                     ("b", "x"): 0.2, ("b", "y"): 0.8},
    ... )
    >>> results = learn(hmm, [["x", "x", "y"]], method="mcem", rng=0, max_iterations=5)
    >>> results.iterations
    5
    >>> sorted(results.model.hidden_states)
    ['a', 'b']
    """
    check_method(method, LEARN_METHODS, "learning method")
    what = f"learn(method={method!r})"
    opts = parse("learn", method, options, option_keywords, what)
    cmodel = ConstrainedGraphicalModel.ensure(model, HiddenMarkovModel)
    observations = list(observations)
    if not observations:
        raise InvalidInputError(f"{what} needs at least one observed sequence")
    start_options(
        opts, Context(model="hmm", constrained=bool(cmodel.constraints)), what
    )
    # Builds (and caches) the representation the learner reads, so an
    # unsupported constraint family raises before any work.
    cmodel.representation(_REPRESENTATION[method])
    learner = _learner(method)
    progress = Progress(opts.progress)
    progress(f"{what} on {plural(len(observations), 'sequence')}")
    results = learner(cmodel, observations, opts, progress)
    finish_options(opts, what)
    progress(
        f"Done: {results.termination_condition} after "
        f"{plural(results.iterations, 'iteration')}"
    )
    if isinstance(model, ConstrainedGraphicalModel):
        results = dataclasses.replace(results, model=cmodel.with_model(results.model))
    return results


def _learner(method: str) -> Callable[..., LearningResults]:
    """The learner of ``method``, imported first so that progress times the learning only."""
    # The MVR learners are imported here so that importing conin does not
    # import torch.
    if method == "mvr_baum_welch":
        from .mvr.baum_welch import _mvr_baum_welch

        return _mvr_baum_welch
    if method == "mvr_generalized_em":
        from .mvr.generalized_em import _mvr_generalized_em

        return _mvr_generalized_em
    return _mcem

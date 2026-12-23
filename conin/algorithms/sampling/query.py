"""The ``sample`` entry point.

Like :func:`~conin.algorithms.inference.map_query`, ``sample`` normalises the
model to a constrained model, validates the method's options
(:mod:`conin.options.sampling`), builds the representation the method runs
on (so an unsupported model type or constraint family raises before any
work), and draws the samples.
"""

import dataclasses
import importlib.util
import time
from typing import Any

from conin.constrained_models import ConstrainedGraphicalModel
from conin.exceptions import InfeasibleQueryError, InvalidInputError
from conin.graphical_models import (
    DiscreteBayesianNetwork,
    DynamicDiscreteBayesianNetwork,
    GraphicalModel,
    HiddenMarkovModel,
)
from conin.graphical_models.assignments import as_sequence
from conin.graphical_models.dynamic_bayesian_network import (
    check_unroll_start,
    create_bn_from_dbn,
)
from conin.options import (
    Context,
    Options,
    finish as finish_options,
    parse,
    start as start_options,
)
from conin.representations.methods import check_method
from conin.representations.unrolled import DEFAULT_DBN_STOP
from conin.util import as_rng
from conin.util.progress import Progress, plural

from .oracle.rejection_hmm import _rejection_draws
from .results import Sample, SampleResults
from .unconstrained.bn import _forward_bn
from .unconstrained.hmm import (
    _filtered,
    _hidden_indices,
    _observed_indices,
    _posterior_indices,
)

SAMPLE_METHODS = ("forward", "ffbs", "rejection", "mvr_ffbs")
"""The ``method`` values of :func:`sample`."""

_MODELS = {
    "forward": (
        DiscreteBayesianNetwork,
        DynamicDiscreteBayesianNetwork,
        HiddenMarkovModel,
    ),
    "rejection": (HiddenMarkovModel,),
    "ffbs": (HiddenMarkovModel,),
    "mvr_ffbs": (HiddenMarkovModel,),
}
"""The model types of each method (a DBN is not a BN subclass)."""

# The representation each HMM method runs on ("forward" on a BN or DBN
# has none: it samples the CPDs, and refuses constraints itself).
_REPRESENTATION = {
    "forward": "matvec",
    "rejection": "oracle",
    "ffbs": "matvec",
    "mvr_ffbs": "mvr",
}

_MODEL_NAMES = {
    DiscreteBayesianNetwork: "Bayesian networks",
    DynamicDiscreteBayesianNetwork: "dynamic Bayesian networks",
    HiddenMarkovModel: "hidden Markov models",
}


def _context(cmodel: ConstrainedGraphicalModel) -> Context:
    model = cmodel.model
    if isinstance(model, HiddenMarkovModel):
        kind = "hmm"
    elif isinstance(model, DynamicDiscreteBayesianNetwork):
        kind = "dbn"
    elif isinstance(model, DiscreteBayesianNetwork):
        kind = "bn"
    else:
        kind = "mn"
    return Context(model=kind, constrained=bool(cmodel.constraints))


def _check_model(method: str, cmodel: ConstrainedGraphicalModel, what: str) -> None:
    """Raise ``InvalidInputError`` if ``method`` does not sample this model type."""
    if not isinstance(cmodel.model, _MODELS[method]):
        names = ", ".join(_MODEL_NAMES[t] for t in _MODELS[method])
        raise InvalidInputError(
            f"{what} samples {names}, not {type(cmodel.model).__name__}"
        )
    if method == "forward" and cmodel.constraints:
        raise InvalidInputError(
            f"{what} samples models without constraints; use "
            "method='rejection' (HMMs) or method='mvr_ffbs' (MVR constraints)"
        )


def sample(
    model: GraphicalModel | ConstrainedGraphicalModel,
    *,
    method: str | None = None,
    num_samples: int = 1,
    evidence: Any = None,
    stop: int | None = None,
    options: Options | None = None,
    **option_keywords: Any,
) -> SampleResults:
    """Draw samples from a graphical model, under its constraints.

    =============== ================================================= ===========
    ``method``      draws                                             models
    =============== ================================================= ===========
    ``forward``     the joint distribution, node by node from its     BN, DBN,
                    parents (no constraints, no evidence); for an     HMM
                    HMM the hidden states and the observations
    ``ffbs``        ``P(hidden | observed)``: forward filtering,      HMM
                    backward sampling (no constraints)
    ``rejection``   the distribution given the constraints (and the   HMM
                    observations): draws from ``forward`` (or
                    ``ffbs``) until the constraints accept
                    (``"oracle"`` and ``"smoek"`` constraints)
    ``mvr_ffbs``    ``P(hidden | observed, C)`` exactly, on the       HMM
                    augmented chain of the ``"mvr"`` constraints
                    (needs torch)
    =============== ================================================= ===========

    ``C`` is the event that every constraint holds.

    Parameters
    ----------
    model : GraphicalModel or ConstrainedGraphicalModel
        The model; a bare model has no constraints.  Convert a pgmpy model
        with :func:`conin.util.pgmpy.convert_pgmpy_to_conin` first.
    method : str, optional
        The sampler (see the table).  By default (``None``) the model and
        its constraints choose (:func:`default_method`): ``forward``, or
        ``ffbs`` for an HMM with observations; for a constrained HMM,
        ``mvr_ffbs`` if it can (MVR constraints, observations, torch
        installed), otherwise ``rejection``.  ``results.method`` says which
        method ran; pass it to keep the same draws for a seed if a later
        version changes the default.
    num_samples : int, optional
        The number of samples to draw (default 1).
    evidence : list or dict, optional
        HMMs only: the observations, as for ``map_query`` (a list or tuple,
        or a dict keyed by the times ``0..T-1``; ``mvr_ffbs`` also takes a
        sparse ``{time: label}`` dict).  ``ffbs`` and ``mvr_ffbs`` need them,
        ``forward`` takes none, and ``rejection`` takes either.  The
        samples then hold the hidden states only.  Evidence on a Bayesian
        network or DBN raises ``NotImplementedError`` for now.
    stop : int, optional
        The last time step of the samples of a DBN or HMM (they cover the
        times ``0..stop``).  A DBN's defaults to ``1``, as in ``map_query``;
        an HMM sampled without observations needs it; with observations it
        defaults to the last one and the observations after it are ignored
        (with sparse ``mvr_ffbs`` observations, it may be after the last).
    options : conin.options.Options, optional
        The method options as one object; not with keywords.
    **option_keywords
        The method options, listed per method in the "Sampling options"
        section of the sampling API docs (:mod:`conin.options.sampling`).
        Every method takes ``rng`` (``None``, a seed or a
        ``numpy.random.Generator``, as everywhere in CONIN; ``mvr_ffbs``
        seeds its torch generator from it) and ``progress``;
        ``rejection`` takes ``max_failures``.  An unknown option raises
        ``TypeError``.

    Returns
    -------
    SampleResults
        ``samples``: a tuple of :class:`~conin.algorithms.sampling.results.Sample`,
        each with ``states`` in the format of ``map_query``'s solutions
        (``{node: state}``, ``{(node, t): state}`` for a DBN, the list of
        hidden states for an HMM, keyed by time if the observations were a
        dict) and, for an HMM sampled without observations, the sampled
        ``observed``; ``states`` lists the ``states`` of every sample.  The
        termination condition is ``"completed"``; ``"max_iterations"``
        (status ``"aborted"``) if ``rejection`` gave up after
        ``max_failures`` rejected draws in a row, with the samples accepted
        until then; or ``"infeasible"`` (no samples) if the observations
        have probability zero or (``mvr_ffbs``) no path satisfies the
        constraints.  See :mod:`conin.algorithms.sampling.results`.

    Raises
    ------
    InvalidInputError
        For an unknown ``method``, an invalid option value, ``num_samples``
        or ``stop``, a model type or constraint family the method does not
        support, constraints with ``forward``, evidence a method does not
        take, or an observation that is not an observable state.
    TypeError
        If ``model`` is not a model, or for an option the method does not
        take.
    NotImplementedError
        For evidence on a Bayesian network or DBN.
    ImportError
        If torch is not installed (``mvr_ffbs``).

    Examples
    --------
    >>> from conin import HiddenMarkovModel, sample
    >>> hmm = HiddenMarkovModel(
    ...     start_probs={"a": 0.5, "b": 0.5},
    ...     transition_probs={("a", "a"): 0.9, ("a", "b"): 0.1,
    ...                       ("b", "a"): 0.1, ("b", "b"): 0.9},
    ...     emission_probs={("a", "x"): 0.8, ("a", "y"): 0.2,
    ...                     ("b", "x"): 0.2, ("b", "y"): 0.8},
    ... )
    >>> results = sample(hmm, stop=4, num_samples=3, rng=0)
    >>> results.method
    'forward'
    >>> results.termination_condition
    <TerminationCondition.completed: 'completed'>
    >>> [len(s.states) for s in results.samples]
    [5, 5, 5]
    >>> posterior = sample(hmm, evidence=["x", "x", "y"], rng=0)
    >>> posterior.method, len(posterior.states[0])
    ('ffbs', 3)
    """
    if isinstance(num_samples, bool) or not isinstance(num_samples, int):
        raise InvalidInputError(f"num_samples must be an int, got {num_samples!r}")
    if num_samples < 1:
        raise InvalidInputError(f"num_samples must be at least 1, got {num_samples}")
    cmodel = ConstrainedGraphicalModel.ensure(model)
    if method is None:
        method = default_method(cmodel, evidence=evidence)
    check_method(method, SAMPLE_METHODS, "sampling method")
    what = f"sample(method={method!r})"
    opts = parse("sample", method, options, option_keywords, what)
    start_options(opts, _context(cmodel), what)
    _check_model(method, cmodel, what)
    observed, stop = _times(method, cmodel, evidence, stop, what)
    repn = (
        cmodel.representation(_REPRESENTATION[method])
        if isinstance(cmodel.model, HiddenMarkovModel)
        else None
    )
    progress = Progress(opts.progress)
    progress(f"{what}: {plural(num_samples, 'sample')}")
    begin = time.perf_counter()
    try:
        results = _SAMPLERS[method](
            cmodel, repn, num_samples, observed, stop, opts, as_rng(opts.rng)
        )
    except InfeasibleQueryError as error:
        results = dict(
            samples=[],
            termination_condition="infeasible",
            termination_message=str(error),
        )
    finish_options(opts, what)
    if isinstance(evidence, dict):
        # Dict observations: the hidden states are keyed by time, as in map_query.
        results["samples"] = [
            dataclasses.replace(s, states=dict(enumerate(s.states)))
            for s in results["samples"]
        ]
    out = SampleResults(
        **results,
        method=method,
        num_requested=num_samples,
        solve_time=time.perf_counter() - begin,
    )
    progress(f"Done: {out.termination_condition}, {plural(len(out.samples), 'sample')}")
    return out


def default_method(
    model: GraphicalModel | ConstrainedGraphicalModel, *, evidence: Any = None
) -> str:
    """The method :func:`sample` uses when ``method`` is not given.

    Without constraints, ``forward``, or for an HMM with observations
    ``ffbs``.  With constraints (HMMs only), ``mvr_ffbs`` if there are
    observations, the constraints all have an ``"mvr"`` representation and
    torch is installed (it samples exactly and never gives up), otherwise
    ``rejection`` if they have an ``"oracle"`` one.  The representations decide (a library constraint goes to the
    first family it can be written in that the method takes), so the default
    is a method that supports the constraints.

    Raises
    ------
    InvalidInputError
        If no method supports the model and its constraints (the message of
        the ``rejection`` method's representation, or the model type).
    """
    cmodel = ConstrainedGraphicalModel.ensure(model)
    if not cmodel.constraints:
        if isinstance(cmodel.model, HiddenMarkovModel) and evidence is not None:
            return "ffbs"
        return "forward"
    if not isinstance(cmodel.model, HiddenMarkovModel):
        raise InvalidInputError(
            "sample has no method for constrained "
            f"{type(cmodel.model).__name__} models yet (only constrained HMMs)"
        )
    # mvr_ffbs samples the hidden states given observations only.
    if evidence is not None and _torch_installed():
        try:
            cmodel.representation("mvr")
        except InvalidInputError:
            pass
        else:
            return "mvr_ffbs"
    try:
        cmodel.representation("oracle")
    except InvalidInputError as error:
        raise InvalidInputError(
            "sample has no default method for these constraints: neither "
            "mvr_ffbs (MVR constraints, with observations) nor rejection "
            f"(oracle or smoek constraints) takes them. {error}"
        ) from None
    return "rejection"


def _torch_installed() -> bool:
    """Whether torch can be imported (without importing it)."""
    return importlib.util.find_spec("torch") is not None


def _times(
    method: str,
    cmodel: ConstrainedGraphicalModel,
    evidence: Any,
    stop: int | None,
    what: str,
) -> tuple[list[Any] | dict[int, Any] | None, int]:
    """The observations (HMMs) and the last time step of the samples.

    Raises
    ------
    InvalidInputError
        For evidence a method does not take, a missing or negative ``stop``,
        or a ``stop`` past the last observation.
    """
    model = cmodel.model
    if stop is not None and (
        isinstance(stop, bool) or not isinstance(stop, int) or stop < 0
    ):
        raise InvalidInputError(f"stop must be a non-negative int, got {stop!r}")
    if not isinstance(model, HiddenMarkovModel):
        if evidence is not None:
            raise NotImplementedError(f"{what} does not take evidence yet")
        if isinstance(model, DynamicDiscreteBayesianNetwork):
            return None, DEFAULT_DBN_STOP if stop is None else stop
        return None, 0
    if evidence is None:
        if method in ("ffbs", "mvr_ffbs"):
            raise InvalidInputError(f"{what} needs the observations (evidence=...)")
        if stop is None:
            raise InvalidInputError(
                f"{what} on an HMM without observations needs stop (the "
                "samples cover the times 0..stop)"
            )
        return None, stop
    if method == "forward":
        raise InvalidInputError(
            f"{what} does not take evidence; use method='ffbs' to sample "
            "the hidden states given the observations"
        )
    if method == "mvr_ffbs" and isinstance(evidence, dict):
        return _sparse_observations(evidence, stop, what)
    observed = as_sequence(evidence, f"evidence (the observations) of {what}")
    last = len(observed) - 1
    if stop is None:
        stop = last
    elif stop > last:
        raise InvalidInputError(
            f"stop={stop} is past the last observation (time {last})"
        )
    return observed[: stop + 1], stop


def _sparse_observations(
    evidence: dict[Any, Any], stop: int | None, what: str
) -> tuple[dict[int, Any], int]:
    """``mvr_ffbs``'s sparse ``{time: label}`` observations, cut at ``stop``.

    ``stop`` defaults to the last observed time and may be after it.
    """
    if not all(type(t) is int and t >= 0 for t in evidence):
        raise InvalidInputError(
            f"The observations of {what} given as a dict must be keyed by "
            f"times (non-negative ints); got the keys {list(evidence)}"
        )
    if stop is None:
        if not evidence:
            raise InvalidInputError(f"{what} needs stop or at least one observation")
        stop = max(evidence)
    return {t: o for t, o in evidence.items() if t <= stop}, stop


# ---------------------------------------------------------------------
# The samplers: each returns the fields of the SampleResults (samples,
# termination_condition, termination_message).
# ---------------------------------------------------------------------


def _completed(samples: list[Sample]) -> dict[str, Any]:
    return dict(samples=samples, termination_condition="completed")


def _forward(cmodel, repn, num_samples, observed, stop, opts, rng):
    model = cmodel.model
    if isinstance(model, HiddenMarkovModel):
        start = repn.start_vec.tolist()
        transition = repn.transition_mat.tolist()
        emission = repn.emission_mat.tolist()
        h2e, o2e = repn.hidden_states, repn.observable_states
        samples = []
        for _ in range(num_samples):
            hidden = _hidden_indices(start, transition, stop + 1, rng)
            obs = _observed_indices(emission, hidden, rng)
            samples.append(
                Sample(states=[h2e[h] for h in hidden], observed=[o2e[o] for o in obs])
            )
        return _completed(samples)
    if isinstance(model, DynamicDiscreteBayesianNetwork):
        check_unroll_start(0)
        model = create_bn_from_dbn(dbn=model, start=0, stop=stop)
    return _completed([Sample(states=s) for s in _forward_bn(model, num_samples, rng)])


def _ffbs(cmodel, repn, num_samples, observed, stop, opts, rng):
    filtered, transition = _filtered(repn, observed)
    h2e = repn.hidden_states
    return _completed(
        [
            Sample(
                states=[h2e[h] for h in _posterior_indices(filtered, transition, rng)]
            )
            for _ in range(num_samples)
        ]
    )


def _rejection(cmodel, repn, num_samples, observed, stop, opts, rng):
    accepted, draws = _rejection_draws(
        repn,
        num_samples,
        observed=observed,
        time_steps=stop + 1,
        max_failures=opts.max_failures,
        rng=rng,
    )
    h2e = repn.hmm.hidden_states
    o2e = repn.hmm.observable_states
    emission = repn.hmm.emission_mat.tolist()
    samples = []
    for hidden in accepted:
        obs = None
        if observed is None:
            obs = [o2e[o] for o in _observed_indices(emission, hidden, rng)]
        samples.append(Sample(states=[h2e[h] for h in hidden], observed=obs))
    if len(samples) == num_samples:
        return _completed(samples)
    return dict(
        samples=samples,
        termination_condition="max_iterations",
        termination_message=(
            f"Rejection sampling stopped after {opts.max_failures + 1} "
            f"rejected draws in a row ({draws} draws in all), with "
            f"{len(samples)} of the {num_samples} samples asked for."
        ),
    )


def _mvr_ffbs(cmodel, repn, num_samples, observed, stop, opts, rng):
    # Imported here so that importing conin does not import torch.
    from .mvr.ffbs import _mvr_ffbs_draws

    return _completed(_mvr_ffbs_draws(cmodel, observed, stop, num_samples, opts, rng))


_SAMPLERS = {
    "forward": _forward,
    "rejection": _rejection,
    "ffbs": _ffbs,
    "mvr_ffbs": _mvr_ffbs,
}
